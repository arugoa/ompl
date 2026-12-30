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

#include "ompl/base/spaces/flat/ResidualStateSpace.h"
#include "ompl/geometric/SimpleSetup.h"
#include "ompl/geometric/planners/rrt/RRTConnect.h"
#include <iostream>

namespace
{
    /** \brief Dimensionless demonstration normal form: y'=v and r'=y. */
    struct Model
    {
        static constexpr int OUTPUT_DIMENSION = 1, OUTPUT_ORDER = 1, RESIDUAL_DIMENSION = 1;
        static constexpr bool IS_AFFINE = true;
        template <class Scalar>
        Eigen::Matrix<Scalar, 1, 1> rate(const Eigen::Matrix<Scalar, 1, 1> &eta, const Eigen::Matrix<Scalar, 1, 1> &,
                                         const Eigen::Matrix<Scalar, 1, 1> &) const
        {
            return eta;
        }
        bool isStateValid(const Eigen::Matrix<double, 1, 1> &eta, const Eigen::Matrix<double, 1, 1> &r) const
        {
            return eta.allFinite() && r.allFinite();
        }
        bool isValid(const Eigen::Matrix<double, 1, 1> &eta, const Eigen::Matrix<double, 1, 1> &v,
                     const Eigen::Matrix<double, 1, 1> &r) const
        {
            return isStateValid(eta, r) && v.allFinite() && std::abs(v[0]) <= 10.;
        }
    };
}  // namespace

int main()
{
    namespace ob = ompl::base;
    using Space = ob::ResidualStateSpace<Model>;
    ob::residual::SteeringOptions options;
    options.integration = ob::residual::Integration::RK4;
    options.verifyGrid = true;
    auto space = std::make_shared<Space>(Model{}, std::vector<double>{1.}, options);
    ob::RealVectorBounds bounds(Space::DIMENSION);
    bounds.setLow(-1.);
    bounds.setHigh(1.);
    space->setBounds(bounds);
    ompl::geometric::SimpleSetup setup(space);
    auto si = setup.getSpaceInformation();
    setup.setStateValidityChecker([space](const ob::State *state) { return space->isStateValid(state); });
    si->setMotionValidator(std::make_shared<ob::ResidualMotionValidator<Space>>(si));
    ob::ScopedState<> start(space), goal(space);
    Space::write(Space::Vector(0., 0.), start.get());
    Space::write(Space::Vector(.1, .05), goal.get());
    setup.setStartAndGoalStates(start, goal);
    setup.setPlanner(std::make_shared<ompl::geometric::RRTConnect>(si, false));
    if (setup.solve(1.) != ob::PlannerStatus::EXACT_SOLUTION)
        return 1;
    const auto &path = setup.getSolutionPath().getStates();
    const auto qualified = space->validatePath(std::vector<const ob::State *>(path.begin(), path.end()),
                                               [si](const ob::State *state) { return si->isValid(state); });
    if (!qualified)
        return 1;
    std::cout << "Qualified " << qualified->size() << " residual-carrying motions.\n";
    return 0;
}
