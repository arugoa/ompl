#include "flask_residual/connector.hpp"
#include "models.hpp"
#include <iostream>
#include <cassert>
using namespace flask_residual;using namespace flask_residual::examples;
template<int Q> struct Flat {
 static constexpr int Outputs=2,Order=Q,Residuals=0,Inputs=2;static constexpr bool Affine=true;
 template<class S> Eigen::Matrix<S,0,1> rate(const Eigen::Matrix<S,2,Q>&,const Eigen::Matrix<S,2,1>&,const Eigen::Matrix<S,0,1>&)const{return {};}
 bool valid(const Eigen::Matrix<double,2,Q>&,const Eigen::Vector2d&,const Eigen::Matrix<double,0,1>&)const{return true;}
};
template<int Q> void boundary_test() {
 Connector<Flat<Q>,3> solver(Flat<Q>{},1.7);
 typename Connector<Flat<Q>,3>::Eta a,b;for(int i=0;i<a.size();i++){a.data()[i]=.01*(i+1);b.data()[i]=-.02*(i+1);}
 auto curve=solver.curve(a,b,Connector<Flat<Q>,3>::Coeff::Constant(.3));
 assert((curve.evaluate(0).template leftCols<Q>()-a).norm()<1e-7);
 assert((curve.evaluate(1.7).template leftCols<Q>()-b).norm()<1e-6);
}
int main() {
 boundary_test<1>();boundary_test<2>();boundary_test<4>();
 Options o;o.integration=Integration::AnalyticalRK4;o.steps=32;o.updates=8;
 Mechanical2 model;
 Connector<Mechanical2> solver(model,.7,o);Eigen::Matrix<double,1,2>a,b;a<<.01,.02;b<<-.02,.01;Eigen::Vector2d r(.03,-.02);
 Connector<Mechanical2>::Coeff c=Connector<Mechanical2>::Coeff::Constant(.1);auto J=solver.terminal_sensitivity(a,b,c,r);
 for(int j=0;j<c.size();j++){auto plus=c,minus=c;plus[j]+=1e-5;minus[j]-=1e-5;
  Eigen::Vector2d fd=(solver.rollout(solver.curve(a,b,plus),r,32).back()-solver.rollout(solver.curve(a,b,minus),r,32).back())/(2e-5);
  assert((fd-J.col(j)).norm()<1e-7);}
 // Euler mode preserves its exact declared recurrence, without hidden RK4.
 o.integration=Integration::Euler;o.verify_grid=false;
 Connector<TowedMass> euler(TowedMass{},.7,o);Eigen::Matrix2d ta=Eigen::Matrix2d::Zero(),tb=ta;tb(0,0)=.02;Eigen::Vector4d ra=Eigen::Vector4d::Zero();
 auto path=euler.curve(ta,tb,Connector<TowedMass>::Coeff::Zero());auto rb=euler.rollout(path,ra,32).back();auto motion=euler.connect(ta,ra,tb,rb);assert(motion.success());
 for(int i=0;i<32;i++){auto j=motion.curve.evaluate(.7*i/32);Eigen::Vector4d rate=TowedMass{}.rate<double>(Eigen::Matrix2d(j.leftCols<2>()),Eigen::Vector2d(j.col(2)),motion.residual[i]);assert((motion.residual[i+1]-motion.residual[i]-.7/32*rate).norm()<1e-14);}
 // Deliberately coarse Euler can close its own endpoint but must fail a strict
 // continuous-model grid check. This prevents the old false-solution failure.
 o.steps=4;o.verify_grid=true;o.grid_tolerance=1e-8;
 Connector<TowedMass> coarse(TowedMass{},1.,o);tb(0,0)=.2;auto wrong=coarse.curve(ta,tb,Connector<TowedMass>::Coeff::Zero());
 auto target=coarse.rollout(wrong,ra,4).back();auto rejected=coarse.connect(ta,ra,tb,target);assert(rejected.status==Status::IntegrationMismatch);
 // Invalid endpoints and local chart singularities fail closed.
 a(0,0)=std::numeric_limits<double>::quiet_NaN();assert(solver.connect(a,r,b,r).status==Status::InvalidInput);
 Mechanical2 local;local.noncollocated=true;Eigen::Matrix<double,1,2> e;e<<1.5707963267948966,0;Eigen::Vector2d rest=Eigen::Vector2d::Zero();
 assert(!local.state_valid(e,rest));
 bool invalid_options=false;try{Options bad;bad.steps=0;Connector<Mechanical2> x(model,1.,bad);}catch(const std::invalid_argument&){invalid_options=true;}assert(invalid_options);
 std::cout<<"boundary orders 1/2/4, analytic sensitivities, Euler recurrence, grid rejection, NaN and singularity tests passed\n";
}
