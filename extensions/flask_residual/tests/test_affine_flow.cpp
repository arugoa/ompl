#include "flask_residual/affine_connector.hpp"
#include "models.hpp"
#include <cassert>
#include <iostream>
#ifdef FR_OMPL_AFFINE
#include "flask_residual/ompl_rrtconnect.hpp"
#include <ompl/util/Console.h>
#endif
using namespace flask_residual;using namespace flask_residual::examples;
int main(){
 TowedMass m;Options o;o.steps=7;o.integration=Integration::AnalyticalAffine;o.verify_grid=true;o.endpoint_tolerance=1e-10;
 AffineConnector<TowedMass> exact(m,.6,o);using S=decltype(exact);S::Eta a=S::Eta::Zero(),b=a;b(0,0)=.36;b(0,1)=1.2;
 S::Residual r=S::Residual::Zero();auto polynomial=exact.curve(a,b,S::Coeff::Zero());
 double maximum=0;for(int count:{7,14,31,128}){auto rows=exact.rollout(polynomial,r,count);for(int i=0;i<=count;i++){
  double t=.6*i/count,w=std::sqrt(3.96),p=.5*std::exp(-.2*t)*(std::cos(w*t)+.2/w*std::sin(w*t));
  double d=.5*std::exp(-.2*t)*(-.2*(std::cos(w*t)+.2/w*std::sin(w*t))-w*std::sin(w*t)+.2*std::cos(w*t));
  Eigen::Vector4d analytical;analytical<<t*t-.5+p,0,2*t+d,0;maximum=std::max(maximum,(rows[i]-analytical).norm());
 }}assert(maximum<1e-12);
 S::Coeff c=S::Coeff::Constant(.1);auto target=exact.rollout(exact.curve(a,b,c),r,31).back();auto answer=exact.connect(a,r,b,target);assert(answer.success());
 assert((exact.rollout(answer.curve,r,128).back()-target).norm()<1e-10);
 auto J=exact.terminal_sensitivity(a,b,c,r);Eigen::VectorXd gradient=exact.effort_metric()*answer.correction;
 Eigen::VectorXd lambda=J.transpose().colPivHouseholderQr().solve(-gradient);assert((gradient+J.transpose()*lambda).norm()<1e-8);
 Options old=o;old.integration=Integration::AnalyticalRK4;Connector<TowedMass> rk(m,.6,old);
 double rk_error=(rk.rollout(polynomial,r,7).back()-exact.rollout(polynomial,r,7).back()).norm();assert(rk_error>1e-7);
 bool overflow=false;try{affine_exponential(Eigen::MatrixXd::Identity(2,2)*1000.,1.);}catch(const std::domain_error&){overflow=true;}assert(overflow);
 std::cout<<"exact continuous affine flow max error="<<maximum<<"; RK4 seven-step error="<<rk_error<<"; continuous finite-basis global optimum passed\n";
#ifdef FR_OMPL_AFFINE
 ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
 using Planner=RRTConnect<TowedMass,4,AffineConnector<TowedMass>>;
 Planner planner(m,{.6},o);auto planned=planner.plan(Planner::pack(a,r),Planner::pack(b,target),Planner::State::Constant(-5),Planner::State::Constant(5),1.,7);
 assert(planned.success&&!planned.motions.empty());
 for(const auto& motion:planned.motions)assert(motion.integration==Integration::AnalyticalAffine);
 std::cout<<"exact affine steering through unmodified author OMPL RRTConnect passed\n";
#endif
}
