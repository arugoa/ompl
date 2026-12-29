// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cmath>
#include <limits>
#include <stdexcept>
namespace flask_residual {
// Gronwall factor for nonnegative logarithmic-norm/Lipschitz upper bounds.
// These are CONDITIONAL bounds: the caller must supply valid uniform constants
// on a domain that contains the whole reference and error tube. Sampled maxima
// are not automatically certified constants.
inline double growth_integral(double lipschitz,double duration) {
  if(!std::isfinite(lipschitz)||lipschitz<0||!std::isfinite(duration)||duration<0)
    throw std::invalid_argument("Finite nonnegative bound and duration required");
  return lipschitz==0?duration:std::expm1(lipschitz*duration)/lipschitz;
}
inline double defect_error_bound(double initial_error,double defect,double lipschitz,double duration) {
  if(!std::isfinite(initial_error)||initial_error<0||!std::isfinite(defect)||defect<0)
    throw std::invalid_argument("Finite nonnegative error/defect required");
  double integral=growth_integral(lipschitz,duration);
  if(initial_error==0&&defect==0)return 0;
  return (initial_error==0?0:std::exp(lipschitz*duration)*initial_error)+(defect==0?0:integral*defect);
}
inline double midpoint_hold_error_bound(double plant_lipschitz,double input_lipschitz,
 double control_derivative_bound,double hold,double duration) {
  if(!std::isfinite(input_lipschitz)||input_lipschitz<0||
     !std::isfinite(control_derivative_bound)||control_derivative_bound<0||!std::isfinite(hold)||hold<0)
    throw std::invalid_argument("Finite nonnegative hold/input bounds required");
  return defect_error_bound(0,input_lipschitz*control_derivative_bound*hold/2,plant_lipschitz,duration);
}
inline bool between_sample_clearance(double sampled_clearance,double speed_bound,
 double sample_spacing,double trajectory_error_bound=0) {
  if(!std::isfinite(sampled_clearance)||!std::isfinite(speed_bound)||speed_bound<0||
     !std::isfinite(sample_spacing)||sample_spacing<0||!std::isfinite(trajectory_error_bound)||trajectory_error_bound<0)
    throw std::invalid_argument("Finite clearance and nonnegative bounds required");
  return sampled_clearance>speed_bound*sample_spacing/2+trajectory_error_bound;
}
} // namespace flask_residual
