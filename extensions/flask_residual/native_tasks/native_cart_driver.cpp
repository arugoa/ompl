#include "continuous_session.hpp"
#include "native_cart.hpp"
#include "native_graph.hpp"
#include "native_held.hpp"
#include "cart_steering.hpp"
#include <ompl/util/Console.h>
#include <fstream>
#include <iomanip>
#include <iostream>
using Model=flask_planning::NativeGraph<flask_planning::NativeCart>;
using Planner=flask_planning::ContinuousSession<Model,4,flask_planning::CartSteering<4>>;
int main(int argc,char** argv){
 if(argc!=3){std::cerr<<"native_cart_driver query-input command-traces\n";return 2;}
 ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);std::ifstream in(argv[1]);std::ofstream traces(argv[2]);
 Model model;double dt;in>>model.total_mass>>model.coupling>>model.inertia>>model.g>>model.cart_damping>>model.pole_damping>>model.low>>model.high>>model.track>>dt;model.check();model.control_dt=dt;
 flask_residual::Options options;options.integration=flask_residual::Integration::AnalyticalRK4;options.verify_grid=true;options.steps=128;options.updates=8;
 int id;Eigen::Vector4d initial,goal;std::cout<<std::setprecision(17);traces<<std::setprecision(17);
 while(in>>id){for(double& x:initial)in>>x;for(double& x:goal)in>>x;
  model.reset_native_cache();Planner::Eta a,b;Planner::Rest ra,rb;model.encode(initial,a,ra);model.encode(goal,b,rb);
  auto cache_start=std::chrono::steady_clock::now();Planner planner(model,{.5,1.,2.,2.5,3.},options);double cache_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-cache_start).count();Planner::State lo,hi;lo<<-model.track,-10.,-4*std::acos(-1.),-20.;hi=-lo;
  auto cold=std::chrono::steady_clock::now();planner.initialize(Planner::pack(a,ra),Planner::pack(b,rb),lo,hi,92005+id);int calls=0;
  while(!planner.advance(.5)){calls++;std::cerr<<"{\"case\":"<<id<<",\"status\":\"searching\",\"chunks\":"<<calls<<",\"vertices\":"<<planner.vertices()<<"}\n";}
  const auto& result=planner.result();double held_seconds=0,error=-1,last_endpoint_error=-1;int one_sided=0,sensitivity_backtracks=0;bool held_ok=false;std::string failure=result.failure;
  if(result.success){
   const auto& physical=model.native->final_plan;held_ok=physical.valid;error=(physical.terminal-goal).norm();last_endpoint_error=error;
   one_sided=model.native->one_sided_columns;sensitivity_backtracks=model.native->sensitivity_backtracks;
   if(held_ok){traces<<"{\"case\":"<<id<<",\"dt\":"<<dt<<",\"initial\":[";for(int j=0;j<4;j++)traces<<(j?",":"")<<initial[j];traces<<"],\"goal\":[";for(int j=0;j<4;j++)traces<<(j?",":"")<<goal[j];traces<<"],\"commands\":[";for(std::size_t j=0;j<physical.holds.size();j++){if(std::abs(physical.holds[j].seconds-dt)>1e-12)throw std::logic_error("Native period changed");traces<<(j?",":"")<<physical.holds[j].command[0];}traces<<"]}\n";traces.flush();}
  }
  std::cout<<"{\"case\":"<<id<<",\"plan_found\":"<<(result.success?"true":"false")<<",\"held_qualified\":"<<(held_ok?"true":"false")<<",\"physical_predicted_error\":"<<error<<",\"refinement_endpoint_error\":"<<(std::isfinite(last_endpoint_error)?last_endpoint_error:-1.)<<",\"one_sided_columns\":"<<one_sided<<",\"sensitivity_backtracks\":"<<sensitivity_backtracks<<",\"setup_seconds\":"<<result.setup_seconds<<",\"model_cache_seconds\":"<<cache_seconds<<",\"search_seconds\":"<<result.search_seconds<<",\"end_refinement_seconds\":"<<result.refinement_seconds<<",\"native_candidate_rejections\":"<<model.native->candidate_rejections<<",\"native_local_refinement_seconds\":"<<model.native->local_refinement_seconds<<",\"whole_path_rejections\":"<<result.whole_path_rejections<<",\"held_end_refinement_seconds\":"<<held_seconds<<",\"planning_wall_seconds\":"<<result.planning_wall_seconds+held_seconds<<",\"attempts\":"<<result.attempted<<",\"edges\":"<<result.motions.size()<<",\"chunks\":"<<calls+1<<",\"failure\":\""<<failure<<"\"}\n";std::cout.flush();
 }
}
