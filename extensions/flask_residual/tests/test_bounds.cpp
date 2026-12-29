#include "flask_residual/bounds.hpp"
#include <cassert>
#include <iostream>
using namespace flask_residual;
int main(){
 // Exact scalar e'=Le+d saturates the conditional defect bound.
 for(double L:{0.,.1,5.})for(double T:{0.,.6,2.4}) {
  double e0=.002,d=.001,exact=L?std::exp(L*T)*e0+d*std::expm1(L*T)/L:e0+d*T;
  assert(std::abs(defect_error_bound(e0,d,L,T)-exact)<1e-10*(1+exact));
 }
 assert(defect_error_bound(0,0,1000,1000)==0);
 assert(std::isinf(defect_error_bound(.1,.1,1000,1000)));
 assert(between_sample_clearance(.02,1.,.01,.001));
 assert(!between_sample_clearance(.002,1.,.01,.001));
 assert(midpoint_hold_error_bound(0,2,3,.01,1)==.03);
 bool rejected=false;try{growth_integral(-1,1);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 std::cout<<"conditional integration/hold/clearance bounds passed\n";
}
