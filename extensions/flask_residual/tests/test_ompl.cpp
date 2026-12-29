#include "flask_residual/ompl_rrtconnect.hpp"
#include "models.hpp"
#include "native_replay.hpp"
#include <ompl/base/spaces/flat/FlatMotion.h>
#include <ompl/util/Console.h>
#include <iostream>
#include <cassert>
using namespace flask_residual;using namespace flask_residual::examples;
struct ObstacleTowed:TowedMass {
  bool state_valid(const Eigen::Matrix2d& e,const Eigen::Vector4d& r)const{return TowedMass::state_valid(e,r)&&e.col(0).norm()>.22&&r.head<2>().norm()>.22;}
  bool valid(const Eigen::Matrix2d& e,const Eigen::Vector2d& v,const Eigen::Vector4d& r)const{return state_valid(e,r)&&TowedMass::valid(e,v,r);}
};
int main() {
  ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
  Options o;o.integration=Integration::AnalyticalRK4;o.verify_grid=true;o.steps=64;o.updates=6;o.endpoint_tolerance=1e-8;
  Connector<Mechanical2> connector(Mechanical2{},.6,o);
  Eigen::Matrix<double,1,2>a,b;a<<0,0;b<<.1,0;Eigen::Vector2d r=Eigen::Vector2d::Zero();
  auto curve=connector.curve(a,b,Connector<Mechanical2>::Coeff::Constant(.2));auto rg=connector.rollout(curve,r,512).back();
  ompl::base::FixedDurationSteering author(2,.6);
  auto baseline=author.steer(a.transpose(),b.transpose());assert(baseline);
  auto ours=connector.curve(a,b,Connector<Mechanical2>::Coeff::Zero());
  for(int i=0;i<=16;i++){double t=.6*i/16;auto actual=ours.evaluate(t);for(int j=0;j<=2;j++){Eigen::VectorXd expected(1);baseline->evaluate(t,j,expected);assert(std::abs(expected[0]-actual(0,j))<1e-10);}}
  using Planner=RRTConnect<Mechanical2>;
  Planner planner(Mechanical2{},{.6},o);auto start=Planner::pack(a,r),goal=Planner::pack(b,rg);
  auto answer=planner.plan(start,goal,Planner::State::Constant(-4),Planner::State::Constant(4),1.,7);
  std::cout<<"direct_ompl success="<<answer.success<<" planning_us="<<answer.planning_wall_seconds*1e6<<" attempts="<<answer.attempted<<"\n";
  assert(answer.success&&!answer.motions.empty());
  auto commands=export_controls(connector,answer.motions.front());assert(commands.valid);
  auto final=execute_open_loop(Mechanical2{},commands);assert((final-commands.goal).norm()<1e-3);
  // A real search, not just a direct connection: both robot and load avoid a disc.
  using ObstaclePlanner=RRTConnect<ObstacleTowed>;
  ObstacleTowed obstacle;ObstaclePlanner search(obstacle,{1.,2.,3.},o);
  Eigen::Matrix2d s=Eigen::Matrix2d::Zero(),g=s;s.col(0)<<-.6,0.;g.col(0)<<.6,0.;
  Eigen::Vector4d rs,rt;rs<<-.6,0,0,0;rt<<.6,0,0,0;
  auto x=ObstaclePlanner::pack(s,rs),y=ObstaclePlanner::pack(g,rt);
  ObstaclePlanner::State lo=ObstaclePlanner::State::Constant(-1.3),hi=ObstaclePlanner::State::Constant(1.3);
  auto routed=search.plan(x,y,lo,hi,10.,23);
  std::cout<<"obstacle_ompl success="<<routed.success<<" failure="<<routed.failure<<" edges="<<routed.motions.size()<<" attempts="<<routed.attempted<<" planning_us="<<routed.planning_wall_seconds*1e6<<"\n";
  assert(routed.success&&routed.motions.size()>1);
  Eigen::Matrix<double,8,1> native=obstacle.join(s,rs);double max_error=0;
  for(auto& motion:routed.motions) {
    Connector<ObstacleTowed> edge(obstacle,motion.curve.duration,o);auto seq=export_controls(edge,motion,.001,1e-5);assert(seq.valid);
    seq.initial=native;native=execute_open_loop(obstacle,seq);max_error=std::max(max_error,(native-seq.goal).norm());
    auto fine=edge.rollout(motion.curve,motion.source,2048);
    for(size_t j=0;j<fine.size();j++) {auto jet=motion.curve.evaluate(motion.curve.duration*j/(fine.size()-1));assert(obstacle.valid(Eigen::Matrix2d(jet.leftCols<2>()),Eigen::Vector2d(jet.col(2)),fine[j]));}
  }
  assert((native-obstacle.join(g,rt)).norm()<1e-3);
  std::cout<<"obstacle native error="<<(native-obstacle.join(g,rt)).norm()<<" max_edge_native_error="<<max_error<<"\n";
  std::cout<<"author parity, directed OMPL search, global carry and native replay passed\n";
}
