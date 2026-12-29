#include "flask_residual/connector.hpp"
#include "models.hpp"
#include <cassert>
#include <iostream>
using namespace flask_residual;using namespace flask_residual::examples;
struct SquaredResidual {
 static constexpr int Outputs=1,Order=1,Residuals=1;static constexpr bool Affine=false;
 template<class S> Eigen::Matrix<S,1,1> rate(const Eigen::Matrix<S,1,1>& e,const Eigen::Matrix<S,1,1>&,const Eigen::Matrix<S,1,1>&)const {Eigen::Matrix<S,1,1> out;out[0]=e[0]*e[0];return out;}
 bool valid(const Eigen::Matrix<double,1,1>& e,const Eigen::Matrix<double,1,1>& v,const Eigen::Matrix<double,1,1>& r)const{return e.allFinite()&&v.allFinite()&&r.allFinite();}
};
int main(){
 Options o;o.integration=Integration::AnalyticalRK4;o.steps=128;o.updates=24;o.backtracks=12;
 using S=Connector<TowedMass>;TowedMass model;S s(model,.6,o);S::Eta a=S::Eta::Zero(),b=a;b.col(0)<<.02,-.01;
 S::Residual r=S::Residual::Zero();S::Coeff known;known<<.3,-.2,.1,.05,-.1,.1,.02,-.03;
 auto target=s.rollout(s.curve(a,b,known),r,128).back();auto answer=s.connect(a,r,b,target);assert(answer.success());
 auto J=s.terminal_sensitivity(a,b,S::Coeff::Zero(),r);auto d=target-s.rollout(s.curve(a,b,S::Coeff::Zero()),r,128).back();
 Eigen::MatrixXd K=Eigen::MatrixXd::Zero(S::P+S::R,S::P+S::R);K.topLeftCorner(S::P,S::P)=s.effort_metric();K.topRightCorner(S::P,S::R)=J.transpose();K.bottomLeftCorner(S::R,S::P)=J;
 Eigen::VectorXd rhs=Eigen::VectorXd::Zero(S::P+S::R);rhs.tail(S::R)=d;Eigen::VectorXd exact=K.fullPivLu().solve(rhs);
 assert((answer.correction-exact.head(S::P)).norm()<1e-7);assert(s.stationarity(answer)<1e-10);
 auto warm=s.connect(a,r,b,target,known);assert(warm.success());assert((warm.correction-answer.correction).norm()<1e-8);
 assert(std::abs(answer.curve.effort()-s.curve(a,b,S::Coeff::Zero()).effort()-s.correction_effort(answer.correction))<1e-8);
 Options bumps=o;bumps.basis=Basis::BoundaryBumps;S other_basis(model,.6,bumps);auto equivalent=other_basis.connect(a,r,b,target);assert(equivalent.success());assert((equivalent.curve.coefficients-answer.curve.coefficients).norm()<1e-6);
 for(int i=0;i<20;i++){S::Coeff z=S::Coeff::Random();S::Coeff null=z-J.transpose()*(J*J.transpose()).ldlt().solve(J*z);assert(s.correction_effort(answer.correction+null)>=s.correction_effort(answer.correction)-1e-9);}
 o.minimum_effort=false;o.basis=Basis::BoundaryBumps;S legacy(model,.6,o);auto old=legacy.connect(a,r,b,target);assert(old.success());
 assert(s.correction_effort(answer.correction)<=legacy.correction_effort(old.correction)+1e-9);
 std::cout<<"affine effort old="<<legacy.correction_effort(old.correction)<<" minimum="<<s.correction_effort(answer.correction)<<" KKT="<<s.stationarity(answer)<<"\n";
 using N=Connector<SquaredResidual>;o.minimum_effort=true;o.basis=Basis::IntegratedLegendre;o.steps=256;N n(SquaredResidual{},1.,o);N::Eta zero=N::Eta::Zero();N::Residual source=N::Residual::Zero(),goal;goal<<.03;N::Coeff start;start<<1.,.6,-.5;
 auto feasible=n.connect(zero,source,zero,goal,start);assert(feasible.success());auto polished=n.polish(feasible,32,1e-8);assert(polished.success());
 Eigen::Matrix3d G;for(int i=0;i<3;i++)for(int j=0;j<3;j++){N::Coeff x=N::Coeff::Zero(),y=x;x[i]=1;y[j]=1;G(i,j)=(n.rollout(n.curve(zero,zero,N::Coeff(x+y)),source,256).back()[0]-n.rollout(n.curve(zero,zero,x),source,256).back()[0]-n.rollout(n.curve(zero,zero,y),source,256).back()[0])/2;}
 Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix3d> eig(n.effort_metric(),G);assert(eig.info()==Eigen::Success);double optimum=.03*eig.eigenvalues()[0];
 std::cout<<"nonlinear feasible="<<n.correction_effort(feasible.correction)<<" polished="<<n.correction_effort(polished.correction)<<" known minimum="<<optimum<<" KKT="<<n.stationarity(polished)<<"\n";
 assert(n.correction_effort(polished.correction)<=n.correction_effort(feasible.correction)+1e-10);
 assert(n.correction_effort(polished.correction)<optimum*1.001);
 assert(n.stationarity(polished)<1e-4);
 std::cout<<"affine global finite-basis optimum and nonlinear stationarity tests passed\n";
}
