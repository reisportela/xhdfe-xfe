"""Numeric snapshot qualifiers for the experimental Stata CUDA entry point."""

from dataclasses import dataclass
import math
import re


class QualifierError(ValueError):
    pass


NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
WORD = r"[^\W\d]\w*"
MISSING = r"\.[a-z]?(?!\w)"
TOKEN = re.compile(rf"{NUMBER}|{MISSING}|{WORD}|==|!=|~=|<=|>=|[+*/^<>&|!~(),.-]|\S")
MISSING_BASE = 2.0**1023
MISSING_STEP = math.ulp(MISSING_BASE)
PRECEDENCE = {
    "|": 1, "&": 2,
    "==": 3, "!=": 3, "~=": 3, "<": 3, "<=": 3, ">": 3, ">=": 3,
    "+": 4, "-": 4, "*": 5, "/": 5, "^": 7,
}
FUNCTIONS = {
    "abs": (1, 1), "sqrt": (1, 1), "floor": (1, 1), "ceil": (1, 1),
    "mod": (2, 2), "missing": (1, None), "inrange": (3, 3), "inlist": (2, None),
}
RANGE = re.compile(r"\s*(f|l|-?[0-9]+)(?:\s*/\s*(f|l|-?[0-9]+))?\s*")


class Qualifiers:
    def __init__(self, text):
        self.names = set()
        self.row_dependent = False
        self.expression = None
        self.bounds = None

        text = text.strip()
        if not text:
            return
        self._tokens = iter(TOKEN.finditer(text))
        self._next = next(self._tokens, None)
        if self._peek() == "if":
            self._pop()
            self.expression = self._expression()
        if self._peek() == "in":
            matched = RANGE.fullmatch(text[self._next.end():])
            if matched is None:
                raise QualifierError("in requires a Stata observation number or range")
            self.bounds = (matched.group(1), matched.group(2) or matched.group(1))
        elif self._peek():
            raise QualifierError("unsupported expression in a resident if qualifier")

    @property
    def positional(self):
        return self.row_dependent or self.bounds is not None

    def _peek(self):
        return self._next.group() if self._next is not None else ""

    def _pop(self):
        token = self._peek()
        self._next = next(self._tokens, None)
        return token

    def _take(self, wanted):
        if self._peek() != wanted:
            raise QualifierError("malformed resident if expression")
        self._pop()

    def _expression(self, above=0):
        left = self._term()
        while PRECEDENCE.get(self._peek(), 0) > above:
            operation = self._pop()
            right = self._expression(PRECEDENCE[operation])
            left = (operation, left, right)
        return left

    def _term(self):
        token = self._pop()
        if token == "(":
            value = self._expression()
            self._take(")")
            return value
        if token in ("-", "~", "!"):
            return ("unary" + token, self._expression(6))
        if re.fullmatch(MISSING, token):
            order = ord(token[1]) - ord("a") + 1 if len(token) == 2 else 0
            return ("missing_literal", order)
        if re.fullmatch(NUMBER, token):
            value = float(token)
            if not 0 <= value < MISSING_BASE:
                raise QualifierError("numeric constant exceeds the Stata nonmissing range")
            return ("literal", value)
        if token in ("_n", "_N"):
            self.row_dependent |= token == "_n"
            return (token,)
        if re.fullmatch(WORD, token) and token not in ("if", "in"):
            if self._peek() == "(":
                return self._function(token)
            self.names.add(token)
            return ("column", token)
        raise QualifierError("if supports resident numeric columns, numeric literals and numeric expressions")

    def _function(self, name):
        if name not in FUNCTIONS:
            raise QualifierError(f"if does not support {name}() on the resident snapshot")
        self._take("(")
        arguments = [self._expression()]
        while self._peek() == ",":
            self._pop()
            arguments.append(self._expression())
        self._take(")")
        lower, upper = FUNCTIONS[name]
        if len(arguments) < lower or (upper is not None and len(arguments) > upper):
            raise QualifierError(f"invalid number of arguments to {name}()")
        return (name, *arguments)

    @staticmethod
    def _bound(endpoint, n):
        if endpoint == "f":
            return 1
        if endpoint == "l":
            return n
        value = int(endpoint)
        return n + value + 1 if value < 0 else value

    def mask(self, xp, columns, n):
        selected = None
        if self.bounds is not None:
            first, last = (self._bound(endpoint, n) for endpoint in self.bounds)
            if not 1 <= first <= last <= n:
                raise QualifierError("in is outside the resident snapshot")
            selected = xp.zeros(n, dtype=xp.bool_)
            selected[first - 1:last] = True

        if self.expression is not None:
            value = _evaluate(xp, columns, n, self.expression)
            if value.uncertain is not None:
                uncertain = value.uncertain if selected is None else value.uncertain & selected
                if bool(xp.any(uncertain)):
                    raise QualifierError(
                        "if depends on a Stata missing-value code that the resident snapshot does not retain. "
                        "Use missing() for any numeric missing, or generate an indicator and capture it too."
                    )
            condition = xp.not_equal(value.data, 0)
            if condition.ndim == 0:
                condition = xp.broadcast_to(condition, (n,)).copy()
            selected = condition if selected is None else selected & condition
        return selected


@dataclass(frozen=True)
class _Operand:
    data: object
    may_be_missing: bool = False
    missing_order: int = 0
    raw_column: str = ""
    uncertain: object = None


def _either(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return left | right


def _ordered(xp, operand):
    # Finite surrogates are only used for ordering . < .a < ... < .z after
    # all ordinary numbers. A captured NaN uses . as its representative.
    if not operand.may_be_missing:
        return operand.data
    order = MISSING_BASE + MISSING_STEP * operand.missing_order
    return xp.where(xp.isnan(operand.data), order, operand.data)


def _code_matters(operation, left, right):
    if not (left.may_be_missing and right.may_be_missing) or left.raw_column == right.raw_column:
        return False
    left_low, left_high = left.missing_order, 26 if left.raw_column else left.missing_order
    right_low, right_high = right.missing_order, 26 if right.raw_column else right.missing_order
    if operation in ("==", "!=", "~="):
        return left_low <= right_high and right_low <= left_high
    if operation == "<":
        return left_low < right_high and left_high >= right_low
    if operation == "<=":
        return left_low <= right_high and left_high > right_low
    if operation == ">":
        return right_low < left_high and right_high >= left_low
    return right_low <= left_high and right_high > left_low


def _compare(xp, operation, left, right):
    methods = {"~=": xp.not_equal, "!=": xp.not_equal, "==": xp.equal, "<": xp.less,
               "<=": xp.less_equal, ">": xp.greater, ">=": xp.greater_equal}
    result = methods[operation](_ordered(xp, left), _ordered(xp, right))
    uncertain = _either(left.uncertain, right.uncertain)
    if _code_matters(operation, left, right):
        uncertain = _either(uncertain, xp.isnan(left.data) & xp.isnan(right.data))
    return _Operand(result, uncertain=uncertain)


def _truth(xp, operand):
    return _Operand(xp.not_equal(operand.data, 0), uncertain=operand.uncertain)


def _logical(operation, left, right):
    if operation == "&":
        result = left.data & right.data
    else:
        result = left.data | right.data
    if left.uncertain is None and right.uncertain is None:
        return _Operand(result)
    left_uncertain = right_uncertain = None
    if left.uncertain is not None:
        permits_left = right.data if operation == "&" else ~right.data
        left_uncertain = left.uncertain & _either(permits_left, right.uncertain)
    if right.uncertain is not None:
        permits_right = left.data if operation == "&" else ~left.data
        right_uncertain = right.uncertain & _either(permits_right, left.uncertain)
    return _Operand(result, uncertain=_either(left_uncertain, right_uncertain))


def _evaluate(xp, columns, n, tree):
    operation, *args = tree
    if operation == "column":
        return _Operand(columns[args[0]], may_be_missing=True, raw_column=args[0])
    if operation == "literal":
        return _Operand(xp.asarray(args[0], dtype=xp.float64))
    if operation == "missing_literal":
        return _Operand(xp.asarray(xp.nan, dtype=xp.float64), may_be_missing=True, missing_order=args[0])
    if operation == "_n":
        return _Operand(xp.arange(1, n + 1, dtype=xp.float64))
    if operation == "_N":
        return _Operand(xp.asarray(n, dtype=xp.float64))
    operands = [_evaluate(xp, columns, n, argument) for argument in args]

    if operation == "missing":
        result = _Operand(xp.asarray(False))
        for operand in operands:
            if operand.may_be_missing:
                missing = _Operand(xp.isnan(operand.data), uncertain=operand.uncertain)
                result = _logical("|", result, missing)
        return result
    if operation == "inlist":
        target, first, *rest = operands
        result = _compare(xp, "==", target, first)
        for operand in rest:
            result = _logical("|", result, _compare(xp, "==", target, operand))
        return result
    if operation in ("~=", "!=", "==", "<", "<=", ">", ">="):
        return _compare(xp, operation, *operands)
    if operation in ("unary!", "unary~"):
        return _Operand(operands[0].data == 0, uncertain=operands[0].uncertain)
    if operation in ("&", "|"):
        return _logical(operation, *(_truth(xp, operand) for operand in operands))

    values = [operand.data for operand in operands]
    uncertain = None
    for operand in operands:
        uncertain = _either(uncertain, operand.uncertain)
    if operation == "inrange":
        target, lower, upper = values
        inside = ~xp.isnan(target) & (xp.isnan(lower) | (target >= lower)) & (
            xp.isnan(upper) | (target <= upper)
        )
        return _Operand(inside, uncertain=uncertain)

    op = {"+": xp.add, "-": xp.subtract, "*": xp.multiply, "/": xp.divide, "^": xp.power,
          "unary-": xp.negative, "abs": xp.abs, "sqrt": xp.sqrt,
          "floor": xp.floor, "ceil": xp.ceil, "mod": xp.mod}[operation]
    # Stata arithmetic promotes results to double and maps overflow/domain errors to missing.
    result = op(*(value.astype(xp.float64, copy=False) for value in values))
    if operation == "mod":
        result = xp.where(values[1] > 0, result, xp.nan)
    if operation == "^":
        result = xp.where(xp.isnan(values[0]) | xp.isnan(values[1]), xp.nan, result)
    result = xp.where(xp.abs(result) < MISSING_BASE, result, xp.nan)
    if operation in ("floor", "ceil"):
        operand = operands[0]
        return _Operand(result, True, operand.missing_order, operand.raw_column, uncertain)
    return _Operand(result, may_be_missing=True, uncertain=uncertain)
