#include "flask_residual/ompl_rrtconnect.hpp"
#include "models.hpp"
#include "native_replay.hpp"
#include <ompl/util/Console.h>
#include <ompl/util/RandomNumbers.h>
#include <iostream>
#include <iomanip>
using namespace flask_residual;using namespace flask_residual::examples;
struct Obstacle:TowedMass {
 bool state_valid(const Eigen::Matrix2d& e,const Eigen::Vector4d& r)const{return TowedMass::state_valid(e,r)&&e.col(0).norm()>.22&&r.head<2>().norm()>.22;}
 bool valid(const Eigen::Matrix2d& e,const Eigen::Vector2d& v,const Eigen::Vector4d& r)const{return state_valid(e,r)&&TowedMass::valid(e,v,r);}
};
int main(int argc,char**argv) {
 ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);ompl::RNG::setSeed(20261228);
 int n=argc>1?std::stoi(argv[1]):100;
 Options o;o.steps=64;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;o.endpoint_tolerance=1e-8;o.updates=6;
 Mechanical2 cart;cart.noncollocated=true;Connector<Mechanical2> connector(cart,.6,o);
 Eigen::Matrix<double,1,2>a,b;a<<0,0;Eigen::Vector2d r=Eigen::Vector2d::Zero();
 for(int i=0;i<n;i++) {
  b<<.02*std::sin(.13*i),.01*std::cos(.19*i);Connector<Mechanical2>::Coeff c=Connector<Mechanical2>::Coeff::Constant(.1);
  auto rg=connector.rollout(connector.curve(a,b,c),r,512).back();using Planner=RRTConnect<Mechanical2>;
  auto cache_begin=std::chrono::steady_clock::now();Planner planner(cart,{.6},o);double cache_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-cache_begin).count();auto result=planner.plan(Planner::pack(a,r),Planner::pack(b,rg),Planner::State::Constant(-2),Planner::State::Constant(2),.1,42+i);
  std::cout<<std::setprecision(16)<<"{\"environment\":\"cart_local_ompl\",\"case\":"<<i<<",\"success\":"<<(result.success?"true":"false")<<",\"planning_us\":"<<result.planning_wall_seconds*1e6<<",\"cache_setup_us\":"<<cache_us<<",\"cold_query_us\":"<<cache_us+result.planning_wall_seconds*1e6<<",\"setup_us\":"<<result.setup_seconds*1e6<<",\"search_us\":"<<result.search_seconds*1e6<<",\"refinement_us\":"<<result.refinement_seconds*1e6<<",\"refinement_levels\":"<<result.refinement_levels<<",\"export_us\":"<<result.export_seconds*1e6<<",\"attempted\":"<<result.attempted<<",\"edges\":"<<result.motions.size()<<"}\n";
 }
 for(int i=0;i<20;i++) {
  using Planner=RRTConnect<Obstacle>;Obstacle model;auto cache_begin=std::chrono::steady_clock::now();Planner planner(model,{1.,2.,3.},o);double cache_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-cache_begin).count();
  Eigen::Matrix2d a=Eigen::Matrix2d::Zero(),b=a;a.col(0)<<-.6,0.;b.col(0)<<.6,0.;Eigen::Vector4d ra,rb;ra<<-.6,0,0,0;rb<<.6,0,0,0;
  auto result=planner.plan(Planner::pack(a,ra),Planner::pack(b,rb),Planner::State::Constant(-1.3),Planner::State::Constant(1.3),2.,100+i);
  Eigen::Matrix<double,8,1> state=model.join(a,ra);double physical=-1;bool valid=result.success;double prep_us=0.,clearance=1e9;Eigen::Vector4d carried=ra;
  for(const auto& original:result.motions) {
   auto motion=original;motion.source=carried;Connector<Obstacle> edge(model,motion.curve.duration,o);
   auto seq=export_controls(edge,motion,.0005,1e-5);prep_us+=seq.seconds*1e6;if(!seq.valid){valid=false;break;}
   carried=edge.rollout(motion.curve,carried,int(seq.actions.size()*2)).back();seq.initial=state;std::vector<Eigen::Matrix<double,8,1>> actual;state=execute_open_loop(model,seq,&actual);
   for(const auto& x:actual)clearance=std::min(clearance,std::min(x.head<2>().norm(),x.segment<2>(2).norm())-.22);
   if(clearance<0)valid=false;
  }
  if(valid)physical=(state-model.join(b,rb)).norm();
  std::cout<<std::setprecision(16)<<"{\"environment\":\"towed_obstacle_ompl\",\"case\":"<<i<<",\"success\":"<<(result.success?"true":"false")<<",\"export_valid\":"<<(valid?"true":"false")<<",\"planning_us\":"<<result.planning_wall_seconds*1e6<<",\"cache_setup_us\":"<<cache_us<<",\"cold_query_us\":"<<cache_us+result.planning_wall_seconds*1e6<<",\"setup_us\":"<<result.setup_seconds*1e6<<",\"search_us\":"<<result.search_seconds*1e6<<",\"refinement_us\":"<<result.refinement_seconds*1e6<<",\"refinement_levels\":"<<result.refinement_levels<<",\"export_us\":"<<result.export_seconds*1e6<<",\"control_prepare_us\":"<<prep_us<<",\"physical_error\":"<<physical<<",\"native_clearance_min\":"<<clearance<<",\"attempted\":"<<result.attempted<<",\"edges\":"<<result.motions.size()<<",\"failure\":\""<<result.failure<<"\"}\n";
 }
}
