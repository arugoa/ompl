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

#ifndef OMPL_BASE_SPACES_FLAT_RESIDUAL_STATE_SPACE_
#define OMPL_BASE_SPACES_FLAT_RESIDUAL_STATE_SPACE_

#include "ompl/base/spaces/RealVectorStateSpace.h"
#include "ompl/base/spaces/flat/ResidualSteering.h"
#include "ompl/base/MotionValidator.h"
#include "ompl/base/SpaceInformation.h"
#include "ompl/util/Exception.h"
#include <memory>
#include <mutex>
#include <optional>

namespace ompl::base
{
    /** \brief Packed output-jet/residual states with directed analytical steering.
     *
     * The model and connection durations are fixed at construction. Bounds and
     * sampling use the ordinary OMPL interfaces. The class neither owns a planner
     * nor installs a sampler, goal policy, task evaluator or execution controller.
     *
     * Extensions use complete edges. With RRTConnect, disable intermediate-state
     * insertion. A returned geometric path must additionally pass validatePath()
     * to qualify its continuously carried residual, without node resets.
     *
     * \tparam Model Supplied analytical normal form, described in residualPlanning.
     * \tparam L Number of endpoint-null output polynomials per output.
     * \tparam Solver Numerical or exact-affine residual steering implementation.
     */
    template <class Model,
              int L = (Model::RESIDUAL_DIMENSION + Model::OUTPUT_DIMENSION - 1) / Model::OUTPUT_DIMENSION + 2,
              class Solver = residual::Steering<Model, L>>
    class ResidualStateSpace : public RealVectorStateSpace
    {
    public:
        /** \brief Fixed-size output boundary jets. */
        using Eta = typename Solver::Eta;
        /** \brief Residual coordinates, which are never independently actuated. */
        using Residual = typename Solver::Residual;
        /** \brief Owned polynomial and residual trajectory. */
        using Motion = typename Solver::Motion;
        /** \brief Complete packed state: output-major jets followed by residuals. */
        using Vector = Eigen::Matrix<double, Solver::D * Solver::Q + Solver::R, 1>;
        /** \brief Number of packed state coordinates. */
        static constexpr unsigned int DIMENSION = Solver::D * Solver::Q + Solver::R;

        /** \brief Cache fixed-duration steering workspaces for this immutable model.
         * Const operations serialize access to the reusable workspaces. Model
         * const methods must themselves be safe for concurrent read access.
         */
        ResidualStateSpace(Model model, const std::vector<double> &durations, residual::SteeringOptions options = {})
          : RealVectorStateSpace(DIMENSION), model_(std::move(model)), options_(options)
        {
            if (durations.empty())
                throw Exception("ResidualStateSpace", "At least one connection duration is required");
            setName("Residual" + getName());
            for (double duration : durations)
                solvers_.push_back(std::make_unique<Solver>(model_, duration, options_));
        }

        /** \brief Pack output-major derivative coordinates followed by the residual. */
        static Vector pack(const Eta &eta, const Residual &residual)
        {
            Vector out;
            for (int d = 0; d < Solver::D; ++d)
                for (int q = 0; q < Solver::Q; ++q)
                    out[d * Solver::Q + q] = eta(d, q);
            if constexpr (Solver::R > 0)
                out.template tail<Solver::R>() = residual;
            return out;
        }

        /** \brief Recover output boundary jets and residual coordinates. */
        static void unpack(const Vector &value, Eta &eta, Residual &residual)
        {
            for (int d = 0; d < Solver::D; ++d)
                for (int q = 0; q < Solver::Q; ++q)
                    eta(d, q) = value[d * Solver::Q + q];
            if constexpr (Solver::R > 0)
                residual = value.template tail<Solver::R>();
        }

        /** \brief Read packed coordinates from an allocated OMPL state. */
        static Vector read(const State *state)
        {
            return Eigen::Map<const Vector>(state->as<StateType>()->values);
        }

        /** \brief Write packed coordinates to an allocated OMPL state. */
        static void write(const Vector &value, State *state)
        {
            Eigen::Map<Vector>(state->as<StateType>()->values) = value;
        }

        /** \brief Check bounds, finite coordinates and the supplied regular-chart predicate. */
        bool isStateValid(const State *state) const
        {
            Eta eta;
            Residual residual;
            const auto value = read(state);
            unpack(value, eta, residual);
            return value.allFinite() && satisfiesBounds(state) && model_.isStateValid(eta, residual);
        }

        /** \brief Find the first valid directed connection over the supplied durations.
         * There is no reverse residual solve or straight-line residual motion.
         */
        std::optional<Motion> steer(const State *from, const State *to) const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return connect(read(from), read(to));
        }

        /** \brief Apply the installed OMPL state checker to a motion's validation grids.
         * The model's own validity checks are retained. This additional callback
         * allows ordinary OMPL collision checkers without embedding a scene here.
         */
        bool isMotionValid(const Motion &motion, const StateValidityCheckerFn &checker) const
        {
            if (!motion.success())
                return false;
            std::lock_guard<std::mutex> lock(mutex_);
            if (!checkRows(motion.curve, motion.residual, checker))
                return false;
            if (options_.verifyGrid)
                for (const auto &solver : solvers_)
                    if (solver->duration() == motion.curve.duration)
                    {
                        try
                        {
                            const auto rows = solver->rollout(motion.curve, motion.source, 2 * options_.steps);
                            return checkRows(motion.curve, rows, checker);
                        }
                        catch (const std::domain_error &)
                        {
                            return false;
                        }
                    }
            return !options_.verifyGrid;
        }

        /** \brief Request full-edge extensions; finite range does not imply residual interpolation. */
        double stepFraction(const State *, const State *, double) const override
        {
            return 1.;
        }

        /** \brief Residual dynamics make interpolation directed. */
        bool hasSymmetricInterpolate() const override
        {
            return false;
        }

        /** \brief Interpolate by a valid forward connection, never by blending residuals.
         * Fractional interpolation throws when no valid connection is found.
         * Complete-edge extension (fraction one) only copies the proposed target;
         * the motion validator remains responsible for accepting that edge.
         */
        void interpolate(const State *from, const State *to, double fraction, State *out) const override
        {
            if (!std::isfinite(fraction))
                throw Exception("ResidualStateSpace", "Finite interpolation fraction required");
            if (fraction <= 0.)
                return copyState(out, from);
            if (fraction >= 1.)
                return copyState(out, to);
            const auto motion = steer(from, to);
            if (!motion)
                throw Exception("ResidualStateSpace", "No valid connection for fractional interpolation");
            interpolate(*motion, fraction, out);
        }

        /** \brief Evaluate a previously accepted motion without independently changing its residual.
         * A shortened polynomial preserves the original time curve. Its residual
         * is integrated forward; exact-affine solvers retain their exact flow.
         */
        void interpolate(const Motion &motion, double fraction, State *out) const
        {
            if (!motion.success() || !std::isfinite(fraction) || fraction < 0. || fraction > 1.)
                throw Exception("ResidualStateSpace", "Invalid motion or interpolation fraction");
            if (fraction == 0.)
                return write(pack(Eta(motion.curve.evaluate(0.).template leftCols<Solver::Q>()), motion.source), out);
            if (fraction == 1.)
                return write(pack(Eta(motion.curve.evaluate(motion.curve.duration).template leftCols<Solver::Q>()),
                                  motion.residual.back()),
                             out);
            auto curve = motion.curve;
            curve.duration *= fraction;
            for (int power = 0; power <= Solver::Curve::DEGREE; ++power)
                curve.coefficients.col(power) *= std::pow(fraction, power);
            Solver solver(model_, curve.duration, options_);
            const auto rows = solver.rollout(curve, motion.source,
                                             std::max(1, static_cast<int>(std::ceil(options_.steps * fraction))));
            write(pack(Eta(curve.evaluate(curve.duration).template leftCols<Solver::Q>()), rows.back()), out);
        }

        /** \brief Reconnect an extracted state sequence from its actual carried residual.
         * Rechecks all edges and, when requested, a complete finer-grid rollout.
         * Failure returns no executable curve sequence; it does not clear a
         * caller's planner tree or declare the planning problem infeasible.
         */
        std::optional<std::vector<Motion>> validatePath(const std::vector<const State *> &states,
                                                        const StateValidityCheckerFn &checker = {}) const
        {
            if (states.empty())
                return std::nullopt;
            std::lock_guard<std::mutex> lock(mutex_);
            if (!isStateValid(states.front()) || (checker && !checker(states.front())))
                return std::nullopt;
            Vector carried = read(states.front());
            std::vector<Motion> motions;
            for (std::size_t i = 1; i < states.size(); ++i)
            {
                if ((read(states[i - 1]).array() == read(states[i]).array()).all() ||
                    (carried.array() == read(states[i]).array()).all())
                    continue;  // Identity edges never reset the carried residual to a nominal node.
                auto motion = connect(carried, read(states[i]));
                if (!motion || !checkRows(motion->curve, motion->residual, checker))
                    return std::nullopt;
                carried = pack(Eta(motion->curve.evaluate(motion->curve.duration).template leftCols<Solver::Q>()),
                               motion->residual.back());
                motions.push_back(std::move(*motion));
            }
            try
            {
                if (options_.verifyGrid)
                {
                    Eta eta;
                    Residual residual;
                    unpack(read(states.front()), eta, residual);
                    for (const auto &motion : motions)
                    {
                        Solver solver(model_, motion.curve.duration, options_);
                        const auto rows = solver.rollout(motion.curve, residual, 2 * options_.steps);
                        if (!solver.isTrajectoryValid(motion.curve, rows) || !checkRows(motion.curve, rows, checker))
                            return std::nullopt;
                        residual = rows.back();
                    }
                    Residual goal;
                    unpack(read(states.back()), eta, goal);
                    if constexpr (Solver::R > 0)
                        if ((residual - goal).template lpNorm<Eigen::Infinity>() > options_.gridTolerance)
                            return std::nullopt;
                }
            }
            catch (const std::domain_error &)
            {
                return std::nullopt;
            }
            return motions;
        }

    private:
        /** \brief Fixed analytical normal form and regular-chart predicates. */
        Model model_;
        /** \brief Fixed local solve and verification settings. */
        residual::SteeringOptions options_;
        /** \brief Cached polynomial/endpoint workspaces, protected by mutex_. */
        std::vector<std::unique_ptr<Solver>> solvers_;
        /** \brief Serialize mutable shooting workspaces in const OMPL operations. */
        mutable std::mutex mutex_;

        /** \brief Check all packed sampled coordinates against the current OMPL bounds. */
        bool checkRows(const typename Solver::Curve &curve, const std::vector<Residual> &rows,
                       const StateValidityCheckerFn &checker = {}) const
        {
            if (rows.size() < 2 || !curve.coefficients.allFinite() || !std::isfinite(curve.duration) ||
                curve.duration <= 0.)
                return false;
            const auto &bounds = getBounds();
            auto release = [this](State *state)
            {
                if (state)
                    freeState(state);
            };
            std::unique_ptr<State, decltype(release)> state(checker ? allocState() : nullptr, release);
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                const auto jet = curve.evaluate(curve.duration * i / (rows.size() - 1));
                const auto value = pack(Eta(jet.template leftCols<Solver::Q>()), rows[i]);
                for (unsigned int j = 0; j < DIMENSION; ++j)
                    if (!std::isfinite(value[j]) || value[j] < bounds.low[j] || value[j] > bounds.high[j])
                        return false;
                if (checker)
                {
                    write(value, state.get());
                    if (!checker(state.get()))
                        return false;
                }
            }
            return true;
        }

        /** \brief Connect complete packed states while the caller holds mutex_. */
        std::optional<Motion> connect(const Vector &from, const Vector &to) const
        {
            if (!from.allFinite() || !to.allFinite())
                return std::nullopt;
            Eta a, b;
            Residual ra, rb;
            unpack(from, a, ra);
            unpack(to, b, rb);
            if (!model_.isStateValid(a, ra) || !model_.isStateValid(b, rb))
                return std::nullopt;
            for (const auto &solver : solvers_)
            {
                auto motion = solver->connect(a, ra, b, rb);
                if (motion.success() && checkRows(motion.curve, motion.residual))
                    return motion;
            }
            return std::nullopt;
        }
    };

    /** \brief Ordinary OMPL motion-validator interface for a ResidualStateSpace.
     * The caller installs the model-aware state checker with SpaceInformation.
     * This class adds no planner, task goal, sampler or execution behavior.
     */
    template <class Space>
    class ResidualMotionValidator : public MotionValidator
    {
    public:
        /** \brief Require SpaceInformation to own a compatible residual state space. */
        explicit ResidualMotionValidator(const SpaceInformationPtr &si) : MotionValidator(si)
        {
            space_ = dynamic_cast<const Space *>(si->getStateSpace().get());
            if (!space_)
                throw Exception("ResidualMotionValidator", "Incompatible state space");
        }

        /** \brief Validate one directed full edge and update OMPL's counters. */
        bool checkMotion(const State *from, const State *to) const override
        {
            std::lock_guard<std::mutex> lock(mutex_);
            bool valid = false;
            if (space_->isStateValid(from) && space_->isStateValid(to) && si_->isValid(from) && si_->isValid(to))
            {
                if ((Space::read(from).array() == Space::read(to).array()).all())
                    valid = true;  // Identity edges consume no model time.
                else
                {
                    const auto motion = space_->steer(from, to);
                    valid = motion &&
                            space_->isMotionValid(*motion, [this](const State *state) { return si_->isValid(state); });
                }
            }
            if (valid)
                ++valid_;
            else
                ++invalid_;
            return valid;
        }

        /** \brief No partial residual prefix is certified on a rejected full edge. */
        bool checkMotion(const State *from, const State *to, std::pair<State *, double> &lastValid) const override
        {
            const bool valid = checkMotion(from, to);
            lastValid.second = valid ? 1. : 0.;
            if (lastValid.first)
                si_->getStateSpace()->copyState(lastValid.first, valid ? to : from);
            return valid;
        }

    private:
        /** \brief Non-owning pointer into si_; avoids a shared-pointer cycle. */
        const Space *space_;
        /** \brief Protect the inherited validity counters during concurrent checks. */
        mutable std::mutex mutex_;
    };
}  // namespace ompl::base
#endif
