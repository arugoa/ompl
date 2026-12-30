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

#ifndef OMPL_BASE_SPACES_FLAT_RESIDUAL_CONTROL_
#define OMPL_BASE_SPACES_FLAT_RESIDUAL_CONTROL_

#include "ompl/base/spaces/flat/ResidualSteering.h"
#include <chrono>

namespace ompl::base::residual
{
    /** \brief Offline held-command settings; the caller must supply its command period. */
    struct HeldControlOptions
    {
        /** \brief Required maximum duration of a held input, in model time units. */
        double holdSeconds = 0.;
        /** \brief Relative convergence tolerance for midpoint command decoding. */
        double implicitTolerance = 1e-11;
        /** \brief Maximum implicit midpoint command iterations. */
        int implicitIterations = 8;
        /** \brief RK4 substeps per held input during analytical decoding. */
        int physicalSubsteps = 1;
        /** \brief Maximum number of commands allocated for one plan. */
        std::size_t maxHolds = 1000000;
    };
    /** \brief Commands predicted by an analytical held-input model, not a native execution certificate. */
    template <class Model>
    struct HeldControlPlan
    {
        static constexpr int NX = Model::OUTPUT_DIMENSION * Model::OUTPUT_ORDER + Model::RESIDUAL_DIMENSION;
        using X = Eigen::Matrix<double, NX, 1>;
        using U = Eigen::Matrix<double, Model::INPUT_DIMENSION, 1>;
        /** \brief One constant physical command and its duration. */
        struct Hold
        {
            /** \brief Physical actuator command in the supplied model units. */
            U command;
            /** \brief Positive duration in model time units. */
            double seconds;
        };
        /** \brief Initial and predicted final physical states. */
        X initial = X::Zero(), terminal = X::Zero();
        /** \brief Commands in temporal order. */
        std::vector<Hold> holds;
        /** \brief Optional physical rollout samples. */
        std::vector<X> states;
        /** \brief Whether all requested analytical checks passed. */
        bool isValid = false;
        /** \brief Empty on success; diagnostic text otherwise. */
        std::string failure;
        /** \brief Wall time spent constructing this result. */
        double seconds = 0;
    };
    /** \brief Evaluate the supplied physical equations at a constant command. */
    template <class Model, class X, class U>
    X physicalRate(const Model &m, const X &x, const U &u)
    {
        if constexpr (Model::INPUT_DIMENSION == 1)
            return m.dynamics(x, u[0]);
        else
            return m.dynamics(x, u);
    }
    /** \brief Advance continuous physical equations by one classical RK4 step. */
    template <class Model, class X, class U>
    X physicalStep(const Model &m, const X &x, const U &u, double h)
    {
        X k1 = physicalRate(m, x, u), k2 = physicalRate(m, X(x + h * .5 * k1), u),
          k3 = physicalRate(m, X(x + h * .5 * k2), u), k4 = physicalRate(m, X(x + h * k3), u);
        return X(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4));
    }
    /** \brief Decode virtual input and chart coordinates into a physical command. */
    template <class Model, class E, class V, class R>
    auto physicalCommand(const Model &m, const E &e, const V &v, const R &r)
    {
        typename HeldControlPlan<Model>::U u;
        if constexpr (Model::INPUT_DIMENSION == 1)
            u[0] = m.control(e, v, r);
        else
            u = m.control(e, v, r);
        return u;
    }
    /** \brief Predict held commands and reject invalid inputs or analytical physical states. */
    template <class Model, class Curve>
    HeldControlPlan<Model>
    decodeHeldControls(const Model &m, const std::vector<Curve> &curves,
                       const typename HeldControlPlan<Model>::X &initial, HeldControlOptions opt = {},
                       const std::function<bool(const typename HeldControlPlan<Model>::X &)> &stateCheck = {},
                       bool saveStates = false)
    {
        static_assert(Model::OUTPUT_ORDER == 2,
                      "This optional sampled decoder currently supports second-order output chains");
        using Result = HeldControlPlan<Model>;
        using X = typename Result::X;
        using U = typename Result::U;
        using Eta = Eigen::Matrix<double, Model::OUTPUT_DIMENSION, 2>;
        using Rest = Eigen::Matrix<double, Model::RESIDUAL_DIMENSION, 1>;
        Result out;
        out.initial = out.terminal = initial;
        auto begin = std::chrono::steady_clock::now();
        auto finish = [&](std::string why)
        {
            out.failure = why;
            out.isValid = why.empty();
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            return out;
        };
        if (!initial.allFinite() || !std::isfinite(opt.holdSeconds) || opt.holdSeconds <= 0 ||
            !std::isfinite(opt.implicitTolerance) || opt.implicitTolerance <= 0 || opt.implicitIterations < 1 ||
            opt.physicalSubsteps < 1)
            return finish("invalid_sampled_options");
        X x = initial;
        Eta e;
        Rest r;
        auto validState = [&](const X &at)
        {
            if (!at.allFinite())
                return false;
            m.encode(at, e, r);
            return m.isStateValid(e, r) && (!stateCheck || stateCheck(at));
        };
        if (!validState(x))
            return finish("invalid_initial_state");
        if (saveStates)
            out.states.push_back(x);
        try
        {
            for (const auto &curve : curves)
            {
                if (!std::isfinite(curve.duration) || curve.duration <= 0 || !curve.coefficients.allFinite())
                    return finish("invalid_curve");
                double required = std::ceil(curve.duration / opt.holdSeconds);
                if (required > opt.maxHolds - out.holds.size() || required > std::numeric_limits<int>::max())
                    return finish("hold_budget");
                int n = std::max(1, int(required));
                double h = curve.duration / n;
                for (int i = 0; i < n; i++)
                {
                    // Exact mean of the polynomial's virtual acceleration on this hold.
                    auto left = curve.evaluate(i * h), right = curve.evaluate((i + 1) * h);
                    Eigen::Matrix<double, Model::OUTPUT_DIMENSION, 1> v = (right.col(1) - left.col(1)) / h;
                    m.encode(x, e, r);
                    U u = physicalCommand(m, e, v, r);
                    bool converged = false;
                    for (int iteration = 0; iteration < opt.implicitIterations; iteration++)
                    {
                        X middle = physicalStep(m, x, u, h * .5);
                        m.encode(middle, e, r);
                        U candidate = physicalCommand(m, e, v, r);
                        if (!candidate.allFinite())
                            return finish("nonfinite_sampled_command");
                        double change = (candidate - u).norm();
                        u = candidate;
                        if (change <= opt.implicitTolerance * (1 + u.norm()))
                        {
                            converged = true;
                            break;
                        }
                    }
                    if (!converged)
                        return finish("implicit_decode_did_not_converge");
                    if (!m.isControlValid(u))
                        return finish("control_bound");
                    out.holds.push_back({u, h});
                    for (int sub = 0; sub < opt.physicalSubsteps; sub++)
                    {
                        x = physicalStep(m, x, u, h / opt.physicalSubsteps);
                        if (!validState(x))
                            return finish("state_constraint");
                        if (saveStates)
                            out.states.push_back(x);
                    }
                }
            }
        }
        catch (const std::domain_error &)
        {
            return finish("sampled_chart_singularity");
        }
        out.terminal = x;
        return finish("");
    }
    /** \brief Replay unchanged commands on a specified analytical RK4 grid. */
    template <class Model>
    typename HeldControlPlan<Model>::X replayHeldControls(const Model &m, const HeldControlPlan<Model> &plan,
                                                          int substeps = 4)
    {
        if (substeps < 1)
            throw std::invalid_argument("Positive replay substeps required");
        auto x = plan.initial;
        for (const auto &hold : plan.holds)
            for (int sub = 0; sub < substeps; sub++)
                x = physicalStep(m, x, hold.command, hold.seconds / substeps);
        return x;
    }

    /** \brief Bounded endpoint correction and independent finer-grid qualification settings. */
    struct HeldControlRefinementOptions
    {
        /** \brief Required command period and analytical propagation settings. */
        HeldControlOptions decode;
        /** \brief Maximum endpoint corrections and line-search halvings. */
        int updates = 8, backtracks = 8;
        /** \brief Shooting tolerance and independent physical endpoint acceptance tolerance. */
        double residualTolerance = 1e-8, physicalTolerance = 1e-3;
        /** \brief Difference scale, relative SVD cutoff and coefficient-step limit. */
        double differenceStep = 1e-4, rankRelative = 1e-12, maxStep = 100.;
    };
    /** \brief Output-curve corrections and held-command endpoint diagnostics. */
    template <class Model,
              int L = (Model::RESIDUAL_DIMENSION + Model::OUTPUT_DIMENSION - 1) / Model::OUTPUT_DIMENSION + 2>
    struct HeldControlRefinement
    {
        using Solver = Steering<Model, L>;
        /** \brief Refined output polynomials. */
        std::vector<typename Solver::Curve> curves;
        /** \brief Independently qualified analytical held commands. */
        HeldControlPlan<Model> plan;
        /** \brief Whether endpoint refinement and independent qualification succeeded. */
        bool success = false;
        /** \brief Empty on success; diagnostic text otherwise. */
        std::string failure;
        /** \brief Independently replayed endpoint error and refinement wall time. */
        double physicalError = std::numeric_limits<double>::infinity(), seconds = 0;
        /** \brief Changes to source and terminal reference jets in physical coordinates. */
        double referenceSourceShift = 0, referenceTerminalShift = 0;
        /** \brief Correction count, rollout count and last endpoint Jacobian rank. */
        int updates = 0, rollouts = 0, rank = 0;
    };
    /** \brief Correct the final output curve against the complete held-command physical endpoint.
     * Earlier edges are retained unchanged. Reference jets parameterize the held
     * input and may differ from physical endpoint jets; the complete physical
     * endpoint is independently checked. This is an offline planning operation.
     */
    template <class Model,
              int L = (Model::RESIDUAL_DIMENSION + Model::OUTPUT_DIMENSION - 1) / Model::OUTPUT_DIMENSION + 2>
    HeldControlRefinement<Model, L>
    refineHeldControls(const Model &m, const std::vector<typename Steering<Model, L>::Curve> &curves,
                       const typename HeldControlPlan<Model>::X &initial,
                       const typename HeldControlPlan<Model>::X &goal, HeldControlRefinementOptions opt = {},
                       const std::function<bool(const typename HeldControlPlan<Model>::X &)> &stateCheck = {})
    {
        using Solver = Steering<Model, L>;
        using Result = HeldControlRefinement<Model, L>;
        using Curve = typename Solver::Curve;
        using Rest = typename Solver::Residual;
        using Eta = typename Solver::Eta;
        using Coeff = typename Solver::Coeff;
        static constexpr int NX = HeldControlPlan<Model>::NX, NE = Solver::D * Solver::Q, NP = Solver::P + NE;
        using Parameters = Eigen::Matrix<double, NP, 1>;
        using Error = typename HeldControlPlan<Model>::X;
        Result out;
        out.curves = curves;
        auto begin = std::chrono::steady_clock::now();
        auto finish = [&](std::string why)
        {
            out.failure = why;
            out.success = why.empty();
            out.plan.isValid = why.empty();
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            return out;
        };
        if (curves.empty() || !initial.allFinite() || !goal.allFinite() || opt.updates < 0 || opt.backtracks < 1 ||
            !std::isfinite(opt.residualTolerance) || opt.residualTolerance <= 0 ||
            !std::isfinite(opt.physicalTolerance) || opt.physicalTolerance <= 0 || !std::isfinite(opt.differenceStep) ||
            opt.differenceStep <= 0 || !std::isfinite(opt.maxStep) || opt.maxStep <= 0 ||
            !std::isfinite(opt.rankRelative) || opt.rankRelative <= 0 || opt.rankRelative >= 1)
            return finish("invalid_refinement_query");
        Eta goalEta;
        Rest goalRest;
        m.encode(goal, goalEta, goalRest);
        if (!m.isStateValid(goalEta, goalRest) || (stateCheck && !stateCheck(goal)))
            return finish("invalid_physical_goal");
        std::vector<Curve> prefix(curves.begin(), curves.end() - 1);
        // Query-domain/geometry constraints are enforced on the final whole path.
        // Trial endpoint maps may cross those constraints, but never bypass the
        // model's finite/chart/input checks and are never exported as valid plans.
        auto head = decodeHeldControls(m, prefix, initial, opt.decode);
        out.rollouts++;
        if (!head.isValid)
            return finish(head.failure);
        SteeringOptions basisOptions;
        basisOptions.steps = 1;
        Solver basis(m, curves.back().duration, basisOptions);
        Parameters c = Parameters::Zero();
        Eta actualSource;
        Rest actualRest;
        m.encode(head.terminal, actualSource, actualRest);
        Eta referenceSource = curves.back().evaluate(0).template leftCols<Solver::Q>();
        Eta referenceGoal = curves.back().evaluate(curves.back().duration).template leftCols<Solver::Q>();
        out.referenceSourceShift = (actualSource - referenceSource).norm();
        auto candidateCurve = [&](const Parameters &at)
        {
            Eta endDelta = goalEta - referenceGoal;
            for (int d = 0; d < Solver::D; d++)
                for (int q = 0; q < Solver::Q; q++)
                    endDelta(d, q) += at[Solver::P + d * Solver::Q + q];
            Curve curve = curves.back();
            curve.coefficients +=
                basis.curve(Eta(actualSource - referenceSource), endDelta, Coeff(at.template head<Solver::P>()))
                    .coefficients;
            return curve;
        };
        auto evaluate = [&](const Parameters &at)
        {
            out.rollouts++;
            return decodeHeldControls(m, std::vector<Curve>{candidateCurve(at)}, head.terminal, opt.decode);
        };
        auto tail = evaluate(c);
        if (!tail.isValid)
            return finish(tail.failure);
        auto error = [&](const auto &plan) { return Error(plan.terminal - goal); };
        Error e = error(tail);
        for (int iteration = 0; e.template lpNorm<Eigen::Infinity>() > opt.residualTolerance; iteration++)
        {
            if (iteration >= opt.updates)
                return finish("sampled_correction_budget");
            Eigen::Matrix<double, NX, NP> J;
            for (int j = 0; j < NP; j++)
            {
                double h = opt.differenceStep * (1 + std::abs(c[j]));
                Parameters plus = c, minus = c;
                plus[j] += h;
                minus[j] -= h;
                auto a = evaluate(plus), b = evaluate(minus);
                if (!a.isValid || !b.isValid)
                    return finish("sampled_sensitivity_domain");
                J.col(j) = (error(a) - error(b)) / (2 * h);
            }
            if (!J.allFinite())
                return finish("nonfinite_sampled_sensitivity");
            Eigen::JacobiSVD<Eigen::Matrix<double, NX, NP>> svd(J, Eigen::ComputeFullU | Eigen::ComputeFullV);
            svd.setThreshold(opt.rankRelative);
            out.rank = svd.rank();
            if (!out.rank)
                return finish("sampled_rank_deficient");
            Parameters delta = solveLeastSquares(svd, -e);
            if (!delta.allFinite())
                return finish("sampled_invalid_step");
            if (out.rank < NX && (J * delta + e).squaredNorm() >= e.squaredNorm() * (1 - 1e-12))
                return finish("sampled_rank_deficient");
            if (delta.norm() > opt.maxStep)
                delta *= opt.maxStep / delta.norm();
            bool improved = false;
            for (int line = 0; line < opt.backtracks; line++)
            {
                Parameters next = c + std::ldexp(1., -line) * delta;
                auto trial = evaluate(next);
                if (!trial.isValid)
                    continue;
                Error nextError = error(trial);
                if (nextError.allFinite() && nextError.squaredNorm() < e.squaredNorm())
                {
                    c = next;
                    e = nextError;
                    tail = std::move(trial);
                    improved = true;
                    break;
                }
            }
            out.updates = iteration + 1;
            if (!improved)
                return finish("sampled_no_descent");
        }
        out.curves.back() = candidateCurve(c);
        out.plan = std::move(head);
        out.referenceTerminalShift =
            (out.curves.back().evaluate(curves.back().duration).template leftCols<Solver::Q>() - goalEta).norm();
        out.plan.holds.insert(out.plan.holds.end(), tail.holds.begin(), tail.holds.end());
        out.plan.terminal = tail.terminal;
        // Independently replay the SAME commands on a four-times-finer analytical grid;
        // fail closed on any input, chart, state/domain, or final physical violation.
        auto x = initial;
        Eta checkEta;
        Rest checkRest;
        for (const auto &hold : out.plan.holds)
        {
            if (!m.isControlValid(hold.command))
                return finish("verified_control_bound");
            for (int sub = 0; sub < 4; sub++)
            {
                x = physicalStep(m, x, hold.command, hold.seconds / 4);
                m.encode(x, checkEta, checkRest);
                if (!x.allFinite() || !m.isStateValid(checkEta, checkRest) || (stateCheck && !stateCheck(x)))
                    return finish("verified_state_constraint");
            }
        }
        out.physicalError = (x - goal).norm();
        if (!std::isfinite(out.physicalError) || out.physicalError > opt.physicalTolerance)
            return finish("verified_physical_goal_mismatch");
        return finish("");
    }
}  // namespace ompl::base::residual

#endif
