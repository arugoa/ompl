// SPDX-License-Identifier: BSD-3-Clause
// A standalone, optional continuous analytical residual connector for FLASK.
#pragma once
#include <Eigen/Dense>
#include <unsupported/Eigen/AutoDiff>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace flask_residual {
enum class Integration { Euler, AnalyticalRK4, AnalyticalAffine };
enum class Basis { BoundaryBumps, IntegratedLegendre };
enum class Status { Success, InvalidInput, RankDeficient, NoConvergence, InvalidTrajectory, IntegrationMismatch };
inline const char* name(Status s) {
  switch(s) {case Status::Success:return "success";case Status::InvalidInput:return "invalid_input";
    case Status::RankDeficient:return "rank_deficient_local_correction";
    case Status::NoConvergence:return "correction_budget_exhausted";
    case Status::IntegrationMismatch:return "integration_grid_mismatch";
    default:return "invalid_trajectory";}
}
struct Options {
  int steps=64, updates=4, backtracks=4;
  int global_refinements=2;
  double endpoint_tolerance=1e-8, rank_relative=1e-10, max_coefficient_step=100.;
  bool verify_grid=false;
  bool minimum_effort=true;
  bool feasibility_fallback=true;
  double grid_tolerance=1e-5;
  Integration integration=Integration::Euler;
  Basis basis=Basis::IntegratedLegendre;
};
inline double falling(int n,int k) {double a=1.;for(int j=0;j<k;j++)a*=n-j;return a;}
inline double choose(int n,int k) {return falling(n,k)/falling(k,k);}
template<class M,class Curve,class Rows,class=void>struct HasBatchValidity:std::false_type{};
template<class M,class Curve,class Rows>struct HasBatchValidity<M,Curve,Rows,
  std::void_t<decltype(std::declval<const M&>().valid_motion(std::declval<const Curve&>(),std::declval<const Rows&>()))>>:std::true_type{};

template<int D,int Q,int L> struct Polynomial {
  static constexpr int Degree=2*Q+L-1;
  Eigen::Matrix<double,D,Degree+1> coefficients=Eigen::Matrix<double,D,Degree+1>::Zero();
  double duration=1.;
  Eigen::Matrix<double,D,Q+1> evaluate(double time) const {
    Eigen::Matrix<double,D,Q+1> out;
    double s=time/duration;
    for(int d=0;d<D;d++)for(int j=0;j<=Q;j++) {
      double v=0.;for(int p=Degree;p>=j;p--)v=v*s+coefficients(d,p)*falling(p,j);
      out(d,j)=v/std::pow(duration,j);
    }
    return out;
  }
  double effort() const {
    // Positive Gaussian quadrature is exact for the polynomial integrand in
    // real arithmetic and avoids cancellation in power-moment cost sums.
    constexpr int N=Degree-Q+1;
    static const auto rule=[](){
      Eigen::MatrixXd jacobi=Eigen::MatrixXd::Zero(N,N);
      for(int i=1;i<N;i++)jacobi(i-1,i)=jacobi(i,i-1)=i/std::sqrt(4.*i*i-1);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(jacobi);
      Eigen::Matrix<double,N,2> result;
      for(int i=0;i<N;i++){result(i,0)=(eig.eigenvalues()[i]+1)/2;result(i,1)=std::pow(eig.eigenvectors()(0,i),2);}
      return result;
    }();
    double energy=0;for(int i=0;i<N;i++)energy+=rule(i,1)*evaluate(duration*rule(i,0)).col(Q).squaredNorm();
    return duration*energy;
  }
};

template<class Model,int L=(Model::Residuals+Model::Outputs-1)/Model::Outputs+2>
class Connector {
 public:
  static constexpr int D=Model::Outputs,Q=Model::Order,R=Model::Residuals,P=D*L;
  static_assert(D>0 && Q>0 && Q<=8 && L>0,"Positive dimensions; tested numerical order range 1..8");
  using Eta=Eigen::Matrix<double,D,Q>;using Residual=Eigen::Matrix<double,R,1>;
  using Coeff=Eigen::Matrix<double,P,1>;using Jacobian=Eigen::Matrix<double,R,P>;
  using Curve=Polynomial<D,Q,L>;
  using Derivatives=Eigen::Matrix<double,P,1>;using AD=Eigen::AutoDiffScalar<Derivatives>;
  template<class S> using EtaT=Eigen::Matrix<S,D,Q>;
  template<class S> using InputT=Eigen::Matrix<S,D,1>;
  template<class S> using RestT=Eigen::Matrix<S,R,1>;
  struct Motion {
    Curve curve;
    Residual source,target;
    Coeff correction=Coeff::Zero();
    std::vector<Residual> residual;
    Status status=Status::InvalidInput;
    int updates=0,rollouts=0,rank=0,solver_phases=1;
    double endpoint_error=std::numeric_limits<double>::infinity();
    double verification_error=0.;
    Integration integration=Integration::Euler;
    bool success() const {return status==Status::Success;}
  };
  Connector(Model model,double duration,Options options={},Residual units=Residual::Ones()):model_(std::move(model)),T_(duration),opt_(options),units_(units) {
    if(!std::isfinite(T_)||T_<=0||opt_.steps<1||opt_.steps>1000000||opt_.updates<0||opt_.backtracks<1||opt_.global_refinements<0||opt_.global_refinements>6||
       !std::isfinite(opt_.endpoint_tolerance)||opt_.endpoint_tolerance<=0||
       !std::isfinite(opt_.max_coefficient_step)||opt_.max_coefficient_step<=0||
       !std::isfinite(opt_.grid_tolerance)||opt_.grid_tolerance<=0||
       !std::isfinite(opt_.rank_relative)||opt_.rank_relative<=0||opt_.rank_relative>=1||
       (opt_.integration!=Integration::Euler&&opt_.integration!=Integration::AnalyticalRK4&&opt_.integration!=Integration::AnalyticalAffine)||
       (opt_.basis!=Basis::BoundaryBumps&&opt_.basis!=Basis::IntegratedLegendre))
      throw std::invalid_argument("Invalid connector duration/options");
    if(!units_.allFinite()||(units_.array()<=0).any())throw std::invalid_argument("Positive finite residual units required");
    if(opt_.integration==Integration::AnalyticalAffine)throw std::invalid_argument("Use AffineConnector for the exact continuous affine flow");
    makeTables();
    prepared_.resize(2*opt_.steps+1);
    if constexpr(Model::Affine && R>0) {
      prepare(Eta::Zero(),Eta::Zero());
      auto z=shoot<AD>(Coeff::Zero(),Residual::Zero());
      for(int i=0;i<R;i++)affineJacobian_.row(i)=z[i].derivatives().transpose()/units_[i];
      if(!affineJacobian_.allFinite())throw std::domain_error("Nonfinite affine endpoint Jacobian");
      Jacobian weighted=affineJacobian_*whitener_;
      if(!weighted.allFinite())throw std::domain_error("Nonfinite weighted affine Jacobian");
      Eigen::JacobiSVD<Jacobian> svd(weighted,Eigen::ComputeFullU|Eigen::ComputeFullV);
      svd.setThreshold(opt_.rank_relative);
      affineMinimum_=whitener_*svd.solve(Eigen::Matrix<double,R,R>::Identity());
    }
  }
  const Model& model() const {return model_;}
  const Options& options() const {return opt_;}
  double duration() const {return T_;}
  // One connector/workspace per planning thread. Returned motions own their data.
  Motion connect(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb,const Coeff& warm=Coeff::Zero()) {
    auto out=solve(a,ra,b,rb,warm,opt_.minimum_effort);
    if constexpr(!Model::Affine&&R>0)if(opt_.minimum_effort&&opt_.feasibility_fallback&&out.status==Status::NoConvergence) {
      // A declared bounded FEASIBILITY fallback retains the v1 solver's root
      // branches instead of treating a failed minimum-effort linearization as
      // unreachability. Native controls, dynamics and validity are unchanged.
      Options legacy_options=opt_;legacy_options.minimum_effort=false;legacy_options.feasibility_fallback=false;legacy_options.basis=Basis::BoundaryBumps;
      Connector legacy(model_,T_,legacy_options,units_);
      auto fallback=legacy.connect(a,ra,b,rb);
      if(fallback.success()) {
        auto seed=curve(a,b,Coeff::Zero());auto transform=basis_.colPivHouseholderQr();
        for(int d=0;d<D;d++) {
          Eigen::Matrix<double,L,1> c=transform.solve((fallback.curve.coefficients.row(d)-seed.coefficients.row(d)).transpose());
          for(int l=0;l<L;l++)fallback.correction[l*D+d]=c[l];
        }
        if((curve(a,b,fallback.correction).coefficients-fallback.curve.coefficients).norm()>1e-7*(1+fallback.curve.coefficients.norm()))fallback.status=Status::InvalidTrajectory;
      }
      fallback.updates+=out.updates;fallback.rollouts+=out.rollouts;fallback.solver_phases=2;
      return fallback;
    }
    return out;
  }
 private:
  Motion solve(const Eta& a,const Residual& ra,const Eta& b,const Residual& rb,const Coeff& warm,bool minimum_effort) {
    Motion result;result.source=ra;result.target=rb;result.integration=opt_.integration;
    if(!a.allFinite()||!b.allFinite()||!ra.allFinite()||!rb.allFinite()||!warm.allFinite())return result;
    prepare(a,b);Coeff c=warm;
    try {
      if constexpr(R>0) {
        Residual e=(shoot<double>(c,ra)-rb).cwiseQuotient(units_);result.rollouts++;
        if constexpr(Model::Affine)if(minimum_effort) {
          // Global minimum output effort IN THIS FIXED-T FINITE BASIS for the
          // declared affine numerical endpoint map. Also valid for warm starts.
          c=affineMinimum_*(affineJacobian_*c-e);
          e=(shoot<double>(c,ra)-rb).cwiseQuotient(units_);result.rollouts++;
          result.updates=1;
        }
        for(int it=0;e.template lpNorm<Eigen::Infinity>()>opt_.endpoint_tolerance;it++) {
          if(!e.allFinite()){result.status=Status::InvalidTrajectory;return result;}
          if(it>=opt_.updates){result.status=Status::NoConvergence;result.correction=c;result.endpoint_error=e.template lpNorm<Eigen::Infinity>();return result;}
          Jacobian J;
          if constexpr(Model::Affine)J=affineJacobian_;
          else {
            auto z=shoot<AD>(c,ra);result.rollouts++;
            for(int i=0;i<R;i++)J.row(i)=z[i].derivatives().transpose()/units_[i];
          }
          if(!J.allFinite()){result.status=Status::InvalidTrajectory;return result;}
          Jacobian system=minimum_effort?Jacobian(J*whitener_):J;
          if(!system.allFinite()){result.status=Status::InvalidTrajectory;return result;}
          Eigen::JacobiSVD<Jacobian> svd(system,Eigen::ComputeFullU|Eigen::ComputeFullV);
          svd.setThreshold(opt_.rank_relative);result.rank=svd.rank();
          if(!result.rank){result.status=Status::RankDeficient;result.endpoint_error=e.template lpNorm<Eigen::Infinity>();return result;}
          Coeff delta;
          if(minimum_effort)delta=whitener_*svd.solve(Residual(J*c-e))-c;
          else delta=svd.solve(-e);
          if(!delta.allFinite()){result.status=Status::RankDeficient;return result;}
          if(delta.norm()>opt_.max_coefficient_step)delta*=opt_.max_coefficient_step/delta.norm();
          bool improved=false;
          for(int line=0;line<opt_.backtracks;line++) {
            Coeff candidate=c+std::ldexp(1.,-line)*delta;
            Residual next=(shoot<double>(candidate,ra)-rb).cwiseQuotient(units_);result.rollouts++;
            if(next.allFinite()&&next.squaredNorm()<e.squaredNorm()) {c=candidate;e=next;improved=true;break;}
          }
          result.updates=it+1;
          if(!improved){result.status=(result.rank<R?Status::RankDeficient:Status::NoConvergence);result.correction=c;result.endpoint_error=e.template lpNorm<Eigen::Infinity>();return result;}
        }
      }
      result.correction=c;result.curve=curve(a,b,c);
      if((result.curve.evaluate(0).template leftCols<Q>()-a).norm()>1e-8*(1+a.norm())||
         (result.curve.evaluate(T_).template leftCols<Q>()-b).norm()>1e-8*(1+b.norm())) {
        result.status=Status::InvalidTrajectory;return result;
      }
      shoot<double>(c,ra,&result.residual);result.rollouts++;
      if constexpr(R>0)result.endpoint_error=(result.residual.back()-rb).cwiseQuotient(units_).template lpNorm<Eigen::Infinity>();
      else result.endpoint_error=0.;
      if(!std::isfinite(result.endpoint_error)||result.endpoint_error>opt_.endpoint_tolerance){result.status=Status::NoConvergence;return result;}
      if(!valid_trajectory(result.curve,result.residual)){result.status=Status::InvalidTrajectory;return result;}
      if(opt_.verify_grid) {
        auto fine=rollout(result.curve,ra,2*opt_.steps);
        if constexpr(R>0)result.verification_error=(fine.back()-rb).cwiseQuotient(units_).template lpNorm<Eigen::Infinity>();
        if(result.verification_error>opt_.grid_tolerance) {result.status=Status::IntegrationMismatch;return result;}
        if(!valid_trajectory(result.curve,fine)){result.status=Status::InvalidTrajectory;return result;}
      }
      result.status=Status::Success;
    } catch(const std::domain_error&) {result.status=Status::InvalidTrajectory;}
    return result;
  }
 public:
  // Diagnostic/reference: exact same model, source and curve, specified grid.
  std::vector<Residual> rollout(const Curve& curve,const Residual& source,int steps) const {
    if(steps<1||curve.duration!=T_)throw std::invalid_argument("Positive rollout grid and matching curve duration required");
    std::vector<Residual> rows;rows.reserve(steps+1);rows.push_back(source);
    double h=T_/steps;
    for(int i=0;i<steps;i++) {
      auto evaluate=[&](double t,const Residual& r){auto j=curve.evaluate(t);return model_.template rate<double>(Eta(j.template leftCols<Q>()),InputT<double>(j.col(Q)),r);};
      Residual r=rows.back(),next;
      if(opt_.integration==Integration::Euler)next=r+h*evaluate(i*h,r);
      else {
        Residual k1=evaluate(i*h,r),k2=evaluate((i+.5)*h,r+h*.5*k1),k3=evaluate((i+.5)*h,r+h*.5*k2),k4=evaluate((i+1)*h,r+h*k3);
        next=r+h/6*(k1+2*k2+2*k3+k4);
      }
      if(!next.allFinite())throw std::domain_error("Nonfinite residual rollout");
      rows.push_back(next);
    }
    return rows;
  }
  Jacobian terminal_sensitivity(const Eta& a,const Eta& b,const Coeff& c,const Residual& source) {
    prepare(a,b);Jacobian J;
    if constexpr(R>0){auto value=shoot<AD>(c,source);for(int i=0;i<R;i++)J.row(i)=value[i].derivatives().transpose();}
    return J;
  }
  const Eigen::Matrix<double,P,P>& effort_metric()const{return effortMetric_;}
  double correction_effort(const Coeff& c)const{return c.dot(effortMetric_*c);}
  // Relative first-order KKT residual in effort-whitened coordinates. This is
  // a numerical stationarity diagnostic, not a sufficient global-optimum test.
  double stationarity(const Motion& m) {
    if constexpr(R==0)return m.correction.norm();
    else {
      Eta a=m.curve.evaluate(0).template leftCols<Q>(),b=m.curve.evaluate(T_).template leftCols<Q>();
      Jacobian J=terminal_sensitivity(a,b,m.correction,m.source);
      for(int i=0;i<R;i++)J.row(i)/=units_[i];
      Jacobian W=J*whitener_;
      Coeff z=whitener_.template triangularView<Eigen::Upper>().solve(m.correction);
      Eigen::JacobiSVD<Eigen::Matrix<double,P,R>> svd(W.transpose(),Eigen::ComputeFullU|Eigen::ComputeFullV);
      svd.setThreshold(opt_.rank_relative);
      Residual lambda=svd.solve(-z);
      return (z+W.transpose()*lambda).norm()/(1+z.norm());
    }
  }
  // Optional bounded nonlinear effort polishing. Feasibility and actual decoded
  // validity are rechecked by connect(); retain the best feasible motion.
  Motion polish(Motion best,int iterations=12,double tolerance=1e-7) {
    if(!best.success()||iterations<0||!std::isfinite(tolerance)||tolerance<=0)return best;
    if constexpr(R>0)for(int it=0;it<iterations;it++) {
      if(stationarity(best)<=tolerance)break;
      Eta a=best.curve.evaluate(0).template leftCols<Q>(),b=best.curve.evaluate(T_).template leftCols<Q>();
      Jacobian J=terminal_sensitivity(a,b,best.correction,best.source);
      for(int i=0;i<R;i++)J.row(i)/=units_[i];
      Eigen::JacobiSVD<Jacobian> svd(J*whitener_,Eigen::ComputeFullU|Eigen::ComputeFullV);
      svd.setThreshold(opt_.rank_relative);
      Coeff delta=whitener_*svd.solve(Residual(J*best.correction))-best.correction;
      bool improved=false;
      for(int line=0;line<opt_.backtracks;line++) {
        auto candidate=connect(a,best.source,b,best.target,Coeff(best.correction+std::ldexp(1.,-line)*delta));
        if(candidate.success()&&correction_effort(candidate.correction)<correction_effort(best.correction)*(1-1e-12)) {
          best=std::move(candidate);improved=true;break;
        }
      }
      if(!improved)break;
    }
    return best;
  }
  bool valid_trajectory(const Curve& curve,const std::vector<Residual>& rows)const {
    if(rows.size()<2||!curve.coefficients.allFinite())return false;
    for(const auto& r:rows)if(!r.allFinite())return false;
    if constexpr(HasBatchValidity<Model,Curve,std::vector<Residual>>::value)
      return model_.valid_motion(curve,rows);
    else {
      for(size_t i=0;i<rows.size();i++) {
        auto j=curve.evaluate(curve.duration*i/(rows.size()-1));
        if(!j.allFinite()||!model_.valid(Eta(j.template leftCols<Q>()),InputT<double>(j.col(Q)),rows[i]))return false;
      }
      return true;
    }
  }
  Curve curve(const Eta& a,const Eta& b,const Coeff& c) const {
    Curve out;out.duration=T_;
    for(int d=0;d<D;d++) {
      Eigen::Matrix<double,2*Q,1> endpoints;
      for(int j=0;j<Q;j++){endpoints[j]=a(d,j)*std::pow(T_,j);endpoints[Q+j]=b(d,j)*std::pow(T_,j);}
      out.coefficients.row(d).template head<2*Q>()=(hermite_*endpoints).transpose();
      for(int l=0;l<L;l++)out.coefficients.row(d)+=(basis_.col(l)*c[l*D+d]).transpose();
    }
    return out;
  }
 private:
  struct Table {Eigen::Matrix<double,Q+1,2*Q> h;Eigen::Matrix<double,Q+1,L> b;};
  struct Prepared {Eigen::Matrix<double,D,Q+1> seed;};
  Model model_;double T_;Options opt_;
  Residual units_;
  Eigen::Matrix<double,2*Q,2*Q> hermite_;
  Eigen::Matrix<double,Curve::Degree+1,L> basis_;
  std::vector<Table> tables_;std::vector<Prepared> prepared_;Jacobian affineJacobian_;
  Eigen::Matrix<double,P,R> affineMinimum_;
  Eigen::Matrix<double,P,P> effortMetric_,whitener_;
  void makeTables() {
    Eigen::Matrix<double,2*Q,2*Q> H=Eigen::Matrix<double,2*Q,2*Q>::Zero();
    for(int j=0;j<Q;j++){H(j,j)=falling(j,j);for(int p=j;p<2*Q;p++)H(Q+j,p)=falling(p,j);}
    hermite_=H.fullPivLu().inverse();
    basis_.setZero();
    // Both bases span the same endpoint-null polynomial space. Integrated
    // shifted Legendre polynomials diagonalize the ACTUAL output-effort metric:
    // d^q b_l/ds^q=sqrt(2(q+l)+1) P_{q+l}(2s-1).
    if(opt_.basis==Basis::IntegratedLegendre) {
      for(int l=0;l<L;l++){int n=Q+l;for(int k=0;k<=n;k++)
        basis_(k+Q,l)=std::sqrt(2*n+1.)*std::pow(-1.,n-k)*choose(n,k)*choose(n+k,k)/falling(k+Q,Q);}
    } else for(int l=0;l<L;l++)for(int a=0;a<=Q;a++)for(int b=0;b<=l;b++)
        basis_(Q+a+b,l)+=choose(Q,a)*std::pow(-1.,a)*choose(l,b)*std::pow(2.,b)*std::pow(-1.,l-b);
    effortMetric_.setZero();
    if(opt_.basis==Basis::IntegratedLegendre)effortMetric_.diagonal().setConstant(1/std::pow(T_,2*Q-1));
    else for(int l=0;l<L;l++)for(int m=0;m<L;m++) {
      long double integral=0;
      for(int i=Q;i<=Curve::Degree;i++)for(int j=Q;j<=Curve::Degree;j++)
        integral+=(long double)basis_(i,l)*basis_(j,m)*falling(i,Q)*falling(j,Q)/(i+j-2*Q+1);
      for(int d=0;d<D;d++)effortMetric_(l*D+d,m*D+d)=double(integral)/std::pow(T_,2*Q-1);
    }
    if(!effortMetric_.allFinite())throw std::invalid_argument("Nonfinite effort metric");
    Eigen::LLT<Eigen::Matrix<double,P,P>> metric(effortMetric_);
    if(metric.info()!=Eigen::Success)throw std::invalid_argument("Numerically singular effort basis");
    whitener_=metric.matrixU().solve(Eigen::Matrix<double,P,P>::Identity());
    tables_.resize(2*opt_.steps+1);
    for(int i=0;i<=2*opt_.steps;i++) {
      double s=double(i)/(2*opt_.steps);
      auto& t=tables_[i];t.h.setZero();t.b.setZero();
      for(int j=0;j<=Q;j++) {
        for(int p=2*Q-1;p>=j;p--)t.h.row(j)=t.h.row(j)*s+hermite_.row(p)*falling(p,j);
        for(int col=0;col<2*Q;col++)t.h(j,col)*=std::pow(T_,col%Q-j);
        for(int p=Curve::Degree;p>=j;p--)t.b.row(j)=t.b.row(j)*s+basis_.row(p)*falling(p,j);
        t.b.row(j)/=std::pow(T_,j);
      }
      if(!t.h.allFinite()||!t.b.allFinite())throw std::invalid_argument("Unrepresentable polynomial derivative grid");
    }
  }
  void prepare(const Eta& a,const Eta& b) {
    Eigen::Matrix<double,D,2*Q> ends;ends<<a,b;
    for(size_t i=0;i<prepared_.size();i++)prepared_[i].seed=ends*tables_[i].h.transpose();
  }
  template<class S> RestT<S> shoot(const Coeff& c,const Residual& source,std::vector<Residual>* saved=nullptr) const {
    RestT<S> r=source.template cast<S>();
    if constexpr(!std::is_same_v<S,double>)for(int i=0;i<R;i++)r[i].derivatives().setZero();
    auto at=[&](int index,const RestT<S>& rest)->RestT<S>{
      Eigen::Matrix<S,D,Q+1> j;
      for(int d=0;d<D;d++)for(int k=0;k<=Q;k++) {
        double value=prepared_[index].seed(d,k);
        for(int l=0;l<L;l++)value+=tables_[index].b(k,l)*c[l*D+d];
        if constexpr(std::is_same_v<S,double>)j(d,k)=value;
        else {j(d,k).value()=value;j(d,k).derivatives().setZero();for(int l=0;l<L;l++)j(d,k).derivatives()[l*D+d]=tables_[index].b(k,l);}
      }
      return model_.template rate<S>(EtaT<S>(j.template leftCols<Q>()),InputT<S>(j.col(Q)),rest);
    };
    if(saved){saved->clear();saved->reserve(opt_.steps+1);saved->push_back(source);}
    double h=T_/opt_.steps;
    for(int i=0;i<opt_.steps;i++) {
      if(opt_.integration==Integration::Euler)r+=h*at(2*i,r);
      else {
        RestT<S> k1=at(2*i,r),k2=at(2*i+1,RestT<S>(r+h*.5*k1)),k3=at(2*i+1,RestT<S>(r+h*.5*k2)),k4=at(2*i+2,RestT<S>(r+h*k3));
        r+=h/6*(k1+2*k2+2*k3+k4);
      }
      if(saved) {
        Residual row;
        for(int j=0;j<R;j++) {if constexpr(std::is_same_v<S,double>)row[j]=r[j];else row[j]=r[j].value();}
        saved->push_back(row);
      }
    }
    return r;
  }
};
} // namespace flask_residual
