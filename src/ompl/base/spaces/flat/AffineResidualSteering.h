/*
 * BSD 3-Clause License
 *
 * Copyright (c) 2026, flask_residual contributors
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/* Author: arugoa */

#ifndef OMPL_BASE_SPACES_FLAT_AFFINE_RESIDUAL_STEERING_
#define OMPL_BASE_SPACES_FLAT_AFFINE_RESIDUAL_STEERING_

#include "ompl/base/spaces/flat/ResidualSteering.h"
#include <unsupported/Eigen/MatrixFunctions>
namespace ompl::base::residual
{
    /** \brief Evaluate a finite affine matrix exponential or reject numerical overflow.
     * This optional header keeps matrix-exponential code out of nonlinear steering.
     */
    inline Eigen::MatrixXd affineExponential(const Eigen::MatrixXd &a, double t)
    {
        Eigen::MatrixXd scaled = a * t;
        if (!scaled.allFinite() || !scaled.cwiseAbs().colwise().sum().allFinite())
            throw std::domain_error("Unrepresentable affine exponential argument");
        Eigen::MatrixXd result = scaled.exp();
        if (!result.allFinite())
            throw std::domain_error("Nonfinite affine exponential");
        return result;
    }
    /** \brief Exact continuous affine residual flow and finite-basis minimum output effort.
     * The model must declare a jointly affine residual rate. Matrix exponentials
     * are cached per fixed model and duration; floating-point conditioning remains.
     * This is not an optimum over durations, obstacle routes or physical actuator effort.
     */
    template <class Model,
              int L = (Model::RESIDUAL_DIMENSION + Model::OUTPUT_DIMENSION - 1) / Model::OUTPUT_DIMENSION + 2>
    class AffineSteering
    {
    public:
        using Base = Steering<Model, L>;
        static constexpr int D = Base::D, Q = Base::Q, R = Base::R, P = Base::P;
        using Curve = typename Base::Curve;
        using Eta = typename Base::Eta;
        using Residual = typename Base::Residual;
        using Coeff = typename Base::Coeff;
        using Motion = typename Base::Motion;
        using Jacobian = typename Base::Jacobian;
        static constexpr int Z = R + D * (Curve::DEGREE + 1) + 1;
        static_assert(Model::IS_AFFINE && R > 0,
                      "Exact affine connector requires the declared jointly affine normal form");
        /** \brief Cache the affine augmented flow and weighted endpoint inverse. */
        AffineSteering(Model model, double duration, SteeringOptions options = {}, Residual units = Residual::Ones())
          : model_(model)
          , duration_(duration)
          , options_(options)
          , units_(units)
          , basis_(model, duration, polynomialOptions(options), units)
        {
            options_.integration = Integration::ExactAffine;
            options_.minimumEffort = true;
            // Base owns polynomial tables/metric only. Its numerical endpoint map is
            // deliberately not used by this connector.
            system_ = Eigen::MatrixXd::Zero(Z, Z);
            Eta e = Eta::Zero();
            Eigen::Matrix<double, D, 1> v = Eigen::Matrix<double, D, 1>::Zero();
            Residual r = Residual::Zero();
            auto b = model_.template rate<double>(e, v, r);
            system_.block(0, Z - 1, R, 1) = b;
            for (int j = 0; j < R; j++)
            {
                Residual unit = r;
                unit[j] = 1;
                system_.block(0, j, R, 1) = model_.template rate<double>(e, v, unit) - b;
            }
            for (int d = 0; d < D; d++)
            {
                int first = R + d * (Curve::DEGREE + 1);
                for (int j = 0; j < Q; j++)
                {
                    Eta unit = e;
                    unit(d, j) = 1;
                    system_.block(0, first + j, R, 1) = model_.template rate<double>(unit, v, r) - b;
                }
                auto unit = v;
                unit[d] = 1;
                system_.block(0, first + Q, R, 1) = model_.template rate<double>(e, unit, r) - b;
                for (int j = 0; j < Curve::DEGREE; j++)
                    system_(first + j, first + j + 1) = 1;
            }
            if (!system_.allFinite())
                throw std::invalid_argument("Nonfinite affine normal form");
            endpoint_ = affineExponential(system_, duration_).topRows(R);
            auto step = affineExponential(system_, duration_ / (2 * options_.steps));
            maps_.resize(2 * options_.steps + 1);
            maps_[0] = Eigen::MatrixXd::Zero(R, Z);
            maps_[0].leftCols(R).setIdentity();
            for (size_t i = 1; i < maps_.size(); i++)
            {
                maps_[i] = maps_[i - 1] * step;
                if (!maps_[i].allFinite())
                    throw std::domain_error("Nonfinite cached affine flow");
            }
            Eigen::LLT<Eigen::Matrix<double, P, P>> metric(basis_.effortMetric());
            whitener_ = metric.matrixU().solve(Eigen::Matrix<double, P, P>::Identity());
            for (int j = 0; j < P; j++)
            {
                Coeff c = Coeff::Zero();
                c[j] = 1;
                auto x = augmented(basis_.curve(Eta::Zero(), Eta::Zero(), c), Residual::Zero());
                x[Z - 1] = 0;
                jacobian_.col(j) = endpoint_ * x;
            }
            scaled_ = jacobian_;
            for (int j = 0; j < R; j++)
                scaled_.row(j) /= units_[j];
            if (!scaled_.allFinite())
                throw std::domain_error("Nonfinite continuous affine endpoint Jacobian");
            Jacobian weighted = scaled_ * whitener_;
            if (!weighted.allFinite())
                throw std::domain_error("Nonfinite weighted continuous affine Jacobian");
            Eigen::JacobiSVD<Jacobian> svd(weighted, Eigen::ComputeFullU | Eigen::ComputeFullV);
            svd.setThreshold(options_.rankRelative);
            rank_ = svd.rank();
            minimum_ = whitener_ * solveLeastSquares(svd, Eigen::Matrix<double, R, R>::Identity());
        }
        /** \brief Return the fixed analytical model. */
        const Model &model() const
        {
            return model_;
        }
        /** \brief Return the fixed affine solve and validation settings. */
        const SteeringOptions &options() const
        {
            return options_;
        }
        /** \brief Return the fixed connection duration. */
        double duration() const
        {
            return duration_;
        }
        /** \brief Construct the endpoint-preserving output polynomial for these coefficients. */
        Curve curve(const Eta &a, const Eta &b, const Coeff &c) const
        {
            return basis_.curve(a, b, c);
        }
        /** \brief Return the positive metric for output-derivative correction effort. */
        const Eigen::Matrix<double, P, P> &effortMetric() const
        {
            return basis_.effortMetric();
        }
        /** \brief Compute correction effort in the selected polynomial basis. */
        double correctionEffort(const Coeff &c) const
        {
            return basis_.correctionEffort(c);
        }
        /** \brief Preserve endpoint jets and solve for the complete residual endpoint. */
        Motion connect(const Eta &a, const Residual &ra, const Eta &b, const Residual &rb,
                       const Coeff &warm = Coeff::Zero()) const
        {
            Motion out;
            out.source = ra;
            out.target = rb;
            out.integration = Integration::ExactAffine;
            out.rank = rank_;
            if (!a.allFinite() || !b.allFinite() || !ra.allFinite() || !rb.allFinite() || !warm.allFinite())
                return out;
            try
            {
                auto seed = curve(a, b, Coeff::Zero());
                Residual target = (rb - Residual(endpoint_ * augmented(seed, ra))).cwiseQuotient(units_);
                out.correction = minimum_ * target;
                out.curve = curve(a, b, out.correction);
                out.updates = 1;
                out.rollouts = 1;
                out.endpointError = (Residual(endpoint_ * augmented(out.curve, ra)) - rb)
                                        .cwiseQuotient(units_)
                                        .template lpNorm<Eigen::Infinity>();
                if (!std::isfinite(out.endpointError) || out.endpointError > options_.endpointTolerance)
                {
                    out.status = SteeringStatus::RankDeficient;
                    return out;
                }
                if ((out.curve.evaluate(0).template leftCols<Q>() - a).norm() > 1e-8 * (1 + a.norm()) ||
                    (out.curve.evaluate(duration_).template leftCols<Q>() - b).norm() > 1e-8 * (1 + b.norm()))
                {
                    out.status = SteeringStatus::InvalidTrajectory;
                    return out;
                }
                out.residual = rollout(out.curve, ra, options_.steps);
                if (!isTrajectoryValid(out.curve, out.residual))
                {
                    out.status = SteeringStatus::InvalidTrajectory;
                    return out;
                }
                if (options_.verifyGrid && !isTrajectoryValid(out.curve, rollout(out.curve, ra, 2 * options_.steps)))
                {
                    out.status = SteeringStatus::InvalidTrajectory;
                    return out;
                }
                out.status = SteeringStatus::Success;
            }
            catch (const std::domain_error &)
            {
                out.status = SteeringStatus::InvalidTrajectory;
            }
            return out;
        }
        /** \brief Propagate the supplied curve from the supplied residual without resets. */
        std::vector<Residual> rollout(const Curve &c, const Residual &r, int steps) const
        {
            if (steps < 1 || steps > 1000000 || c.duration != duration_ || !c.coefficients.allFinite() ||
                !r.allFinite())
                throw std::invalid_argument("Invalid exact affine rollout");
            std::vector<Residual> rows;
            rows.reserve(steps + 1);
            auto initial = augmented(c, r);
            if (steps == options_.steps || steps == 2 * options_.steps)
            {
                int stride = 2 * options_.steps / steps;
                for (int i = 0; i <= steps; i++)
                    rows.push_back(Residual(maps_[i * stride] * initial));
            }
            else
            {
                auto step = affineExponential(system_, duration_ / steps);
                Eigen::VectorXd x = initial;
                rows.push_back(r);
                for (int i = 0; i < steps; i++)
                {
                    x = step * x;
                    rows.push_back(Residual(x.head(R)));
                }
            }
            for (const auto &row : rows)
                if (!row.allFinite())
                    throw std::domain_error("Nonfinite affine residual");
            return rows;
        }
        /** \brief Check finite values and the caller-supplied validity predicate along the samples. */
        bool isTrajectoryValid(const Curve &c, const std::vector<Residual> &r) const
        {
            return basis_.isTrajectoryValid(c, r);
        }
        /** \brief Differentiate the residual endpoint with respect to nullspace coefficients. */
        Jacobian terminalSensitivity(const Eta &, const Eta &, const Coeff &, const Residual &) const
        {
            return jacobian_;
        }

    private:
        /** \brief Restrict the numerical base to polynomial-table construction. */
        static SteeringOptions polynomialOptions(SteeringOptions o)
        {
            if (o.steps < 1 || o.steps > 1000000)
                throw std::invalid_argument("Invalid affine sampling grid");
            o.steps = 1;
            o.integration = Integration::Euler;
            return o;
        }
        /** \brief Supplied immutable jointly affine analytical normal form. */
        Model model_;
        /** \brief Fixed positive time horizon. */
        double duration_;
        /** \brief Numerical acceptance and sampling settings. */
        SteeringOptions options_;
        /** \brief Positive scaling of residual endpoint errors. */
        Residual units_;
        /** \brief Polynomial construction and effort metric; no numerical residual flow is used. */
        Base basis_;
        /** \brief Cached rank of the weighted endpoint map. */
        int rank_ = 0;
        /** \brief Augmented affine generator and fixed-time residual endpoint map. */
        Eigen::MatrixXd system_, endpoint_;
        /** \brief Residual flow maps on the validation grid. */
        std::vector<Eigen::MatrixXd> maps_;
        /** \brief Endpoint Jacobian in physical and scaled residual coordinates. */
        Jacobian jacobian_, scaled_;
        /** \brief Cached weighted endpoint inverse. */
        Eigen::Matrix<double, P, R> minimum_;
        /** \brief Inverse square root of the output-effort metric. */
        Eigen::Matrix<double, P, P> whitener_;
        /** \brief Pack residual, physical-time polynomial derivatives and affine constant. */
        Eigen::VectorXd augmented(const Curve &c, const Residual &r) const
        {
            Eigen::VectorXd x = Eigen::VectorXd::Zero(Z);
            x.head(R) = r;
            x[Z - 1] = 1;
            for (int d = 0; d < D; d++)
                for (int j = 0; j <= Curve::DEGREE; j++)
                    x[R + d * (Curve::DEGREE + 1) + j] = c.coefficients(d, j) * falling(j, j) / std::pow(duration_, j);
            return x;
        }
    };
}  // namespace ompl::base::residual

#endif
