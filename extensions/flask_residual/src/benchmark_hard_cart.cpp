#include "flask_residual/ompl_rrtconnect.hpp"
#include "models.hpp"
#include "native_replay.hpp"
#include <ompl/util/Console.h>
#include <iostream>
#include <iomanip>
#include <fstream>
using namespace flask_residual;using namespace flask_residual::examples;
int main(int argc,char** argv){double hold_dt=argc>1?std::stod(argv[1]):.0005;ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);int id;double a0,a1,r0,r1,b0,b1,g0,g1;std::ofstream saved;if(argc>3)saved.open(argv[3]);
 Options o;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;o.steps=128;o.updates=8;
 Mechanical2 model;using Planner=RRTConnect<Mechanical2>;
 while(std::cin>>id>>a0>>a1>>r0>>r1>>b0>>b1>>g0>>g1){
  Eigen::Matrix<double,1,2>a,b;a<<a0,a1;b<<b0,b1;Eigen::Vector2d ra(r0,r1),rb(g0,g1);
  Planner planner(model,{.6,1.2,2.4},o);Planner::State low,high;low<<-.25,-.5,-.2,-.5;high=-low;
  auto result=planner.plan(Planner::pack(a,ra),Planner::pack(b,rb),low,high,2.,1000+id);
  if(saved&&result.success){saved<<std::setprecision(17)<<id<<" "<<result.motions.size();auto initial=model.join(a,ra),goal=model.join(b,rb);for(double x:initial)saved<<" "<<x;for(double x:goal)saved<<" "<<x;for(const auto& m:result.motions){saved<<" "<<m.curve.duration;for(int j=0;j<m.curve.coefficients.size();j++)saved<<" "<<m.curve.coefficients.data()[j];for(double x:m.source)saved<<" "<<x;for(double x:m.target)saved<<" "<<x;for(double x:m.correction)saved<<" "<<x;}saved<<"\n";}
  std::vector<double> holds{hold_dt};if(argc>2)holds={.0005,.00005,.000025};
  for(double hold_dt:holds){auto native_begin=std::chrono::steady_clock::now();
  Eigen::Vector4d physical=model.join(a,ra);Eigen::Vector2d carried=ra;bool valid=result.success;double error=-1;
  for(const auto& original:result.motions){auto m=original;m.source=carried;Connector<Mechanical2> edge(model,m.curve.duration,o);auto seq=export_controls(edge,m,hold_dt,1e-5);if(!seq.valid){valid=false;break;}carried=edge.rollout(m.curve,carried,int(seq.actions.size()*2)).back();seq.initial=physical;physical=execute_open_loop(model,seq);}
  if(valid)error=(physical-model.join(b,rb)).norm();
  std::cout<<std::setprecision(16)<<"{\"case\":"<<id<<",\"plan\":"<<(result.success?"true":"false")<<",\"verified_export\":"<<(valid?"true":"false")<<",\"physical_error\":"<<error<<",\"native_goal_pass\":"<<((valid&&error<1e-3)?"true":"false")<<",\"hold_dt\":"<<hold_dt<<",\"control_prepare_and_native_verify_us\":"<<std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-native_begin).count()<<",\"planning_us\":"<<result.planning_wall_seconds*1e6<<",\"refinement_us\":"<<result.refinement_seconds*1e6<<",\"refinement_levels\":"<<result.refinement_levels<<",\"edges\":"<<result.motions.size()<<",\"attempts\":"<<result.attempted<<",\"failure\":\""<<result.failure<<"\"}\n";
  }
 }
}
