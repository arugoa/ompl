#include "flask_residual/connector.hpp"
#include "models.hpp"
#include <iostream>
#include <cassert>
using namespace flask_residual;using namespace flask_residual::examples;
int main() {
  Options o;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;
  Connector<Mechanical2> c(Mechanical2{},1.,o);
  Eigen::Matrix<double,1,2>a,b;a<<0.,0.;b<<.2,0.;Eigen::Vector2d ra(0.,0.);
  auto curve=c.curve(a,b,Connector<Mechanical2>::Coeff::Constant(.2));
  auto rb=c.rollout(curve,ra,64).back();auto motion=c.connect(a,ra,b,rb);
  std::cout<<name(motion.status)<<" error="<<motion.endpoint_error<<" iterations="<<motion.updates<<"\n";
  assert(motion.success());assert((motion.curve.evaluate(0).leftCols<2>()-a).norm()<1e-10);
  assert((motion.curve.evaluate(1).leftCols<2>()-b).norm()<1e-10);
  Eigen::Vector2d changed_source=ra+Eigen::Vector2d(1e-4,-1e-4);
  auto warm=c.connect(a,changed_source,b,rb,motion.correction);
  assert(warm.success()&&(warm.source-changed_source).norm()==0.);
  assert((warm.residual.back()-rb).norm()<1e-8);
  Connector<TowedMass> tow(TowedMass{},1.,o);Eigen::Matrix2d ta=Eigen::Matrix2d::Zero(),tb=ta;tb.col(0)<<.2,-.1;
  auto tm=tow.curve(ta,tb,Connector<TowedMass>::Coeff::Constant(.4));Eigen::Vector4d tr=Eigen::Vector4d::Zero();
  auto tg=tow.rollout(tm,tr,64).back();auto result=tow.connect(ta,tr,tb,tg);
  std::cout<<name(result.status)<<" affine_error="<<result.endpoint_error<<"\n";assert(result.success());assert(result.updates==1);
  Connector<InvariantResidual> inv(InvariantResidual{},1.,o);Eigen::Matrix<double,1,1>zero;zero<<0.;auto impossible=inv.connect(a,zero,b,Eigen::Matrix<double,1,1>::Ones());assert(!impossible.success());
  Connector<FlatDoubleIntegrator> flat(FlatDoubleIntegrator{},1.,o);auto fm=flat.connect(a,{},b,{});assert(fm.success());
  // A minimum-effort local linearization can miss a root found by the v1
  // coordinate geometry. Its explicit bounded fallback must preserve that root
  // and convert the returned correction into the current basis coordinates.
  Options branch=o;branch.steps=128;branch.updates=16;branch.endpoint_tolerance=1e-9;branch.feasibility_fallback=false;
  Eigen::Matrix<double,1,2> sa,sb;sa<<-.01009551655772524,.02110164492195487;sb<<-.04875782125599527,.006875671900342069;
  Eigen::Vector2d sr(.01017467602741124,.02312397980191373),sg(.01632228290807217,-.005292374893558954);
  Connector<Mechanical2> primary(Mechanical2{},1.2,branch);assert(!primary.connect(sa,sr,sb,sg).success());
  branch.feasibility_fallback=true;Connector<Mechanical2> safeguarded(Mechanical2{},1.2,branch);auto recovered=safeguarded.connect(sa,sr,sb,sg);
  assert(recovered.success()&&recovered.solver_phases==2);
  assert((safeguarded.curve(sa,sb,recovered.correction).coefficients-recovered.curve.coefficients).norm()<1e-7);
  std::cout<<"connector tests passed\n";
}
