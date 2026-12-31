#ifndef HDFE_IV_HPP
#define HDFE_IV_HPP

#include <Eigen/Dense>
#include <vector>

namespace hdfe {
namespace detail {

class ParallelWorkObserver;
Eigen::MatrixXd project_endogenous(const Eigen::MatrixXd& instrument_matrix,
                                   const Eigen::MatrixXd& endogenous,
                                   int num_exogenous,
                                   const Eigen::VectorXd* weights,
                                   ParallelWorkObserver* parallel_observer,
                                   Eigen::MatrixXd* projection_low);
Eigen::MatrixXd project_endogenous(const Eigen::MatrixXd& instrument_matrix,
                                   const Eigen::MatrixXd& endogenous,
                                   int num_exogenous,
                                   const Eigen::VectorXd* weights,
                                   ParallelWorkObserver* parallel_observer);

Eigen::MatrixXd project_endogenous(const Eigen::MatrixXd& instrument_matrix,
                                   const Eigen::MatrixXd& endogenous,
                                   int num_exogenous,
                                   const Eigen::VectorXd* weights);

// The first stage read by columns: `gram` holds the cross-products of the instruments (the exogenous regressors, then
// the excluded ones) followed by the endogenous regressors, and the fitted values are written into `fitted`, one
// column per endogenous regressor, in one pass over fixed blocks of rows on a team. Nothing is copied. False, with
// `fitted` unspecified, when the design is not plainly well resolved: project_endogenous() then takes the fit.
bool project_endogenous_columns(const std::vector<const double*>& instruments,
                                int num_exogenous,
                                const Eigen::MatrixXd& gram,
                                Eigen::Index rows,
                                const std::vector<double*>& fitted,
                                int threads,
                                ParallelWorkObserver* parallel_observer);

}  // namespace detail
}  // namespace hdfe

#endif  // HDFE_IV_HPP
