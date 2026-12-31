// Included by xhdfe_plugin.cpp inside its anonymous namespace.
namespace ram {
using namespace hdfe::rcpu;
struct Snapshot {
    std::string frame;
    std::vector<std::string> names;
    Eigen::MatrixXd data;
    int readers = 0;
    double seconds = 0;
    double project_seconds = 0, project_absorb_s = 0;
    std::size_t project_copy_bytes = 0;
    int project_threads = 0, project_workers = 0, project_method = 0;
    Clock::time_point project_start;
    std::shared_ptr<Geometry> geometry;
    std::shared_ptr<Projection> projection;
    std::size_t bytes() const { return data.size()*sizeof(double); }
};
struct Session {
    std::uint64_t generation = 0, ticket = 0;
    std::unique_ptr<Snapshot> snapshot;
    std::unique_ptr<Snapshot> candidate;
    std::unique_ptr<Fit> pending;
};
Session& session() {
    static Session s;
    return s;
}
void put(std::string name, std::string value) {
    name = "_ram_"+name;
    if (SF_macro_save(name.data(),value.data())) throw std::runtime_error("rcpu: cannot deliver diagnostics");
}
template<typename T> void number(const char* key,T x) { put(key,std::to_string(x)); }
std::vector<std::string> tokens(const std::string& list, int expected) {
    std::istringstream input(list);
    std::vector<std::string> values;
    for (std::string value; input>>value;) values.push_back(value);
    if (static_cast<int>(values.size())!=expected) throw std::runtime_error("rcpu: incomplete column description");
    return values;
}
struct Column { int index; double* ptr; };
// The only Stata access in the worker region is the qualified numeric read.
// Do not normalise .a ... .z to ordinary missing.
template<bool Capture>
int scan(std::vector<Column> const& cols,int n,int requested,int& readers) {
    if (requested<1 || cols.empty()) return 198;
    int failed=0, active=0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 498;
    const int team=std::min(requested,omp_get_num_procs());
#pragma omp parallel num_threads(team) reduction(max:failed) reduction(+:active)
#endif
    {
        bool work=false;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i=0;i<n;++i) {
            if (failed>0) continue;
            work=true;
            for (const auto& c:cols) {
                double z;
                if (SF_vdata(c.index,i+1,&z)) { failed=498; break; }
                if constexpr (Capture) c.ptr[i]=z;
                else if (!same_word(z,c.ptr[i])) { failed=459; break; }
            }
        }
        active+=work;
    }
    readers=active;
    if (active<1) return 498;
    if (SW_stopflag || SF_poll()) return 1;
    return failed;
}
void report(const Snapshot* s,std::uint64_t generation) {
    number("active",s?1:0);
    number("generation",generation);
    number("N",s?s->data.rows():0);
    number("columns",s?s->data.cols():0);
    number("host_bytes",s?s->bytes():0);
    number("structure_bytes",s && s->geometry?s->geometry->payload():0);
    number("projection_bytes",s && s->projection?s->projection->payload():0);
    number("projection_cols",s && s->projection?s->projection->columns():0);
    number("capture_threads",s?s->readers:0);
    number("capture_seconds",s?s->seconds:0);
    put("frame",s?s->frame:"");
    const bool prepared=s && s->projection && s->projection->prepared;
    number("prepared",int(prepared));
    const int full=prepared?s->geometry->count:0;
    const int retained=prepared?static_cast<int>(s->projection->value.y_tilde.size()):0;
    number("project_N_full",full);
    number("project_N",retained);
    number("project_singletons",full-retained);
    number("project_iterations",prepared?s->projection->value.iterations:0);
    number("project_certified",prepared && s->projection->value.precision_certified?1:0);
    number("project_threads",prepared?s->project_threads:0);
    number("project_workers",prepared?s->project_workers:0);
    number("project_method",prepared?s->project_method:0);
    number("project_seconds",prepared?s->project_seconds:0);
    number("project_absorb_s",prepared?s->project_absorb_s:0);
    number("project_copy_bytes",prepared?s->project_copy_bytes:0);
    std::ostringstream residual;
    residual.precision(17);
    residual << (prepared?s->projection->value.abs_residual_rel:0.0);
    put("project_rel",residual.str());
}
ST_retcode manage(const ParsedArgs& args, const std::string& task) {
    auto& s=session();
    if (task=="ram_discard") { s.candidate.reset(); return 0; }
    if (task=="ram_inspect" || task=="ram_publish") {
        if (!s.candidate || !s.candidate->projection || !s.candidate->projection->prepared ||
            args.get_required("ticket")!=std::to_string(s.ticket))
            throw std::runtime_error("rcpu: incomplete preparation");
        if (task=="ram_inspect") {
            report(s.candidate.get(),s.generation+1);
            return 0;
        }
        if (SW_stopflag || SF_poll()) return 1;
        s.pending.reset();
        s.snapshot=std::move(s.candidate);
        ++s.generation;
        return 0;
    }
    if (task=="ram_abort") { s.pending.reset(); return 0; }
    if (task=="ram_commit") {
        if (!s.pending || !s.snapshot || args.get_required("ticket")!=std::to_string(s.ticket))
            throw std::runtime_error("rcpu: expired fit transaction");
        if (s.pending->geometry && !(s.snapshot->projection && s.snapshot->projection->prepared)) {
            s.snapshot->geometry=std::move(s.pending->geometry);
            s.snapshot->projection=std::move(s.pending->projection);
        }
        s.pending.reset();
        return 0;
    }
    if (task=="ram_status") { report(s.snapshot.get(),s.generation); return 0; }
    if (task=="ram_clear") {
        s.pending.reset();
        s.candidate.reset();
        s.snapshot.reset();
        report(nullptr,s.generation);
        return 0;
    }
    if ((task!="ram_capture" && task!="ram_stage") || SF_nobs()<1 || SF_nvars()<1) return 198;
    s.candidate.reset();
    const auto start=Clock::now();
    auto next=std::make_unique<Snapshot>();
    next->frame=args.get_required("frame");
    next->names=tokens(args.get_required("columns"),SF_nvars());
    next->data.resize(SF_nobs(),SF_nvars());
    std::vector<Column> cols;
    for (int i=0;i<SF_nvars();++i) cols.push_back({i+1,next->data.col(i).data()});
    const int rc=scan<true>(cols,SF_nobs(),parse_int(args.get_required("readers"),"readers"),next->readers);
    if (rc) return rc;
    next->seconds=elapsed(start);
    if (task=="ram_stage") {
        number("prepare_ticket",++s.ticket);
        next->project_start=Clock::now();
        s.candidate=std::move(next);
        return 0;
    }
    report(next.get(),s.generation+1);
    if (SW_stopflag || SF_poll()) return 1;
    s.pending.reset();
    s.snapshot.swap(next);
    ++s.generation;
    return 0;
}
int bind(Fit& f,const ParsedArgs& args,const ObservationMap& obs,int p,int nfe,int nclust,
         bool drop,const hdfe::detail::RuntimeControls& controls) {
    auto& state=session();
    state.pending.reset();
    const auto start=Clock::now();
    f.preparing=args.has("ram_prepare");
    if (f.preparing && (!state.candidate || state.candidate->projection ||
        args.get_required("ram_prepare")!=std::to_string(state.ticket)))
        throw std::runtime_error("rcpu: expired preparation");
    auto& source=f.preparing?state.candidate:state.snapshot;
    if (!source) throw std::runtime_error("rcpu: run xhdfeupload varlist, ram first");
    auto& s=*source;
    if (s.frame!=args.get_required("ram_frame") || s.data.rows()!=SF_nobs()) return 459;
    const auto names=tokens(args.get_required("ram_columns"),1+p+nfe+nclust);
    std::vector<Column> cols;
    std::vector<int> effects;
    std::vector<int> rhs;
    std::vector<bool> seen(s.names.size());
    f.columns.push_back(nullptr);
    for (const auto& name:names) {
        const auto it=std::find(s.names.begin(),s.names.end(),name);
        if (it==s.names.end()) return 459;
        const int k=static_cast<int>(it-s.names.begin());
        const int idx=static_cast<int>(f.columns.size());
        auto* column=s.data.col(k).data();
        if (!seen[k]) cols.push_back({idx,column});
        seen[k]=true;
        f.columns.push_back(column);
        if (idx<=1+p) rhs.push_back(k);
        if (idx>1+p && idx<=1+p+nfe) effects.push_back(k);
    }
    if (!f.preparing) {
        const int rc=scan<false>(cols,SF_nobs(),parse_int(args.get_required("ram_readers"),"ram_readers"),f.readers);
        if (rc) return rc;
        f.checked=cols.size()*s.data.rows()*sizeof(double);
    }
    f.verify=elapsed(start);
    f.begin=Clock::now();
    if (args.get_required("ram_structure")!="1") return 0;
    auto& old=s.geometry;
    f.structure_hit=old && old->drop==drop && old->effects==effects && old->first==obs.in1 &&
        old->count==obs.n && old->selection==obs.obs;
    if (f.structure_hit) {
        f.geometry=old;
        f.reason="structure";
    } else {
        f.reason=old?"geometry_changed":"cold";
        f.geometry=std::make_shared<Geometry>();
        auto& g=*f.geometry;
        g.effects=std::move(effects);
        g.drop=drop;
        g.first=obs.in1;
        g.count=obs.n;
        g.selection=obs.obs;
    }
    if (args.get_required("ram_projection")!="1") return 0;
    // Keep every input option, excluding only Stata's temporary output names.
    // The generation owns the immutable, typed, ordered input columns.
    auto next=std::make_shared<Projection>();
    next->subsets=args.kv.count("ram_subsets") && args.get_required("ram_subsets")=="1";
    next->prepared=f.preparing;
    const bool prepared_contract=f.preparing || (s.projection && s.projection->prepared);
    if (next->subsets) next->rhs=std::move(rhs);
    for (const auto& [k,v]:args.kv) {
        if (prepared_contract && (k=="ram_prepare" || k=="runtime_bytes" ||
                                  (k=="absorption_cache_mode" && v=="off"))) continue;
        if (k.rfind("s_",0)==0 || k.rfind("m_",0)==0 || k=="b" || k=="V" ||
            k=="dof_table" || k=="cluster_diag" || k=="omit_reason" || k=="omit_priority") continue;
        // The marker is a transport index after the model columns. Both
        // read paths must still match the exact marked rows in Geometry.
        if (next->subsets && (k=="p" || k=="ram_columns" || k=="nclust" ||
                             k=="se_type" || k=="cluster_fe_map" || k=="sample_marker" ||
                             k=="checked_read" || k=="esample_prefilled"))
            next->model[k]=v;
        else next->key[k]=v;
    }
    for (const auto& [k,v]:controls.choices()) {
        if (prepared_contract && k=="XHDFE_ABSORPTION_CACHE_MODE" && v.value=="off") continue;
        // The effective RAM switches are already in the key. Their origin
        // and the packed transport length need not agree across commands.
        if (prepared_contract && (k=="XHDFE_RCPU_SUBSETS" || k=="XHDFE_RCPU_STRUCTURE" ||
                                  k=="XHDFE_RCPU_PROJECTION")) continue;
        // Explicit preparation ends before OLS. These two covariance controls
        // are evaluated afresh for each fit, just like se_type and nclust.
        const bool inference_only = prepared_contract && next->subsets &&
            (k=="XHDFE_HC_COLUMNS" || k=="XHDFE_CLUSTER_COLUMNS");
        auto& signature = inference_only ? next->model : next->key;
        signature["setting:"+k]=std::to_string(static_cast<int>(v.origin))+":"+v.value;
    }
    if (f.structure_hit && s.projection && s.projection->key==next->key) {
        const bool exact=s.projection->prepared ? s.projection->rhs==next->rhs
                                                : s.projection->model==next->model;
        f.projection_hit=exact || s.projection->covers(*next,f.positions);
        if (f.projection_hit) {
            f.reason=exact?(s.projection->prepared?"projection_prepared":"projection"):"projection_subset";
            f.projection=s.projection;
            f.replacement=std::move(next);
            return 0;
        }
    }
    if (f.structure_hit) f.reason=s.projection?"model_changed":"projection_empty";
    f.positions.clear();
    f.projection=std::move(next);
    return 0;
}
// Only the candidate being prepared or a covered request can use the
// snapshot directly. The request's indices, not the stored projection's
// order, describe the input buffers. The outcome is a separate vector.
bool contiguous_inputs(const Fit& f,const ObservationMap& obs,int p) {
    if (p<1 || !obs.contiguous || obs.in1!=1 || obs.n!=SF_nobs() ||
        !f.projection || !f.projection->prepared || !f.projection->subsets) return false;
    if (!f.preparing && (!f.structure_hit || !f.projection_hit || !f.replacement)) return false;
    const auto& rhs=f.preparing ? f.projection->rhs : f.replacement->rhs;
    if (rhs.size()!=static_cast<std::size_t>(p)+1) return false;
    const auto first=rhs.begin()+1;
    if (std::find(first,rhs.end(),rhs.front())!=rhs.end()) return false;
    return std::adjacent_find(first,rhs.end(),[](int a,int b){ return b!=a+1; })==rhs.end();
}
void prepared(Fit& f) {
    auto& s=session();
    if (!s.candidate || !f.geometry || !f.projection || !f.projection->prepared ||
        !f.projection->team || !f.projection->value.precision_certified ||
        !f.projection->value.converged || f.projection->value.gpu_used ||
        f.projection->columns()!=f.projection->rhs.size() ||
        f.projection->value.y_tilde.size()<=0)
        throw std::runtime_error("rcpu: incomplete preparation");
    auto& next=*s.candidate;
    next.geometry=std::move(f.geometry);
    next.projection=std::move(f.projection);
    next.project_copy_bytes=f.copied;
    next.project_threads=f.project_threads;
    next.project_workers=f.project_workers;
    next.project_method=f.project_method;
    next.project_absorb_s=f.absorb;
    next.project_seconds=elapsed(next.project_start);
}
void stage(std::unique_ptr<Fit> f) {
    auto& s=session();
    const bool prepared_hit=f->projection_hit && f->projection && f->projection->prepared;
    if (s.snapshot->projection && s.snapshot->projection->prepared) {
        // A miss still estimates the requested model. Keep the explicit
        // preparation available for the next covered request.
        f->geometry=s.snapshot->geometry;
        f->projection=s.snapshot->projection;
    }
    number("ticket",++s.ticket);
    number("generation",s.generation);
    number("structure_hit",int(f->structure_hit));
    number("projection_hit",int(f->projection_hit));
    number("prepared_hit",int(prepared_hit));
    number("borrowed",int(f->borrowed));
    const bool origin=f->projection && (!f->projection->prepared || prepared_hit);
    number("origin_iterations",origin?f->projection->value.iterations:0);
    number("origin_certified",origin && f->projection->value.precision_certified?1:0);
    number("readers",f->readers);
    number("workers",f->workers);
    number("checked_bytes",f->checked);
    number("copy_bytes",f->copied);
    number("structure_bytes",f->geometry?f->geometry->payload():0);
    number("projection_bytes",f->projection?f->projection->payload():0);
    number("projection_cols",f->projection?f->projection->columns():0);
    number("verify_s",f->verify);
    number("materialise_s",f->materialise);
    number("prepare_s",f->prepare);
    number("absorb_s",f->absorb);
    number("inference_s",f->inference);
    number("sample_s",f->publish);
    put("reason",f->reason);
    f->owner=nullptr;
    f->columns.clear();
    s.pending=std::move(f);
}
} // namespace ram
