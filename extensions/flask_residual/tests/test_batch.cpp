#include "flask_residual/connector.hpp"
#include "models.hpp"
#include <cassert>
#include <iostream>
using namespace flask_residual;using namespace flask_residual::examples;
struct Batch:FlatDoubleIntegrator {
 static inline int calls=0;bool permit=true;
 template<class Curve,class Rows>bool valid_motion(const Curve&,const Rows&)const {calls++;return permit;}
};
int main(){Options o;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;
 Eigen::Matrix<double,1,2>a,b;a<<0,0;b<<.1,0;
 Batch yes;Connector<Batch> accepted(yes,1.,o);assert(accepted.connect(a,{},b,{}).success());assert(Batch::calls==2);
 Batch no;no.permit=false;Connector<Batch> rejected(no,1.,o);assert(rejected.connect(a,{},b,{}).status==Status::InvalidTrajectory);
 bool bad_units=false;try{Connector<InvariantResidual> invalid(InvariantResidual{},1.,o,Eigen::Matrix<double,1,1>::Zero());}catch(const std::invalid_argument&){bad_units=true;}assert(bad_units);
 std::cout<<"batch validity hook on coarse/fine grids and invalid-unit rejection passed\n";
}
