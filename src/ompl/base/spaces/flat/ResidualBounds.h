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

#ifndef OMPL_BASE_SPACES_FLAT_RESIDUAL_BOUNDS_
#define OMPL_BASE_SPACES_FLAT_RESIDUAL_BOUNDS_

#include <cmath>
#include <limits>
#include <stdexcept>
namespace ompl::base::residual
{
    /** \brief Gronwall factor for a nonnegative uniform logarithmic-norm/Lipschitz bound.
     * The constant must hold on a domain containing the complete reference and
     * error tube; sampled maxima do not automatically certify such a constant.
     */
    inline double growthIntegral(double lipschitz, double duration)
    {
        if (!std::isfinite(lipschitz) || lipschitz < 0 || !std::isfinite(duration) || duration < 0)
            throw std::invalid_argument("Finite nonnegative bound and duration required");
        return lipschitz == 0 ? duration : std::expm1(lipschitz * duration) / lipschitz;
    }
    /** \brief Conditional state-error bound from initial error and a uniform flow defect. */
    inline double defectErrorBound(double initialError, double defect, double lipschitz, double duration)
    {
        if (!std::isfinite(initialError) || initialError < 0 || !std::isfinite(defect) || defect < 0)
            throw std::invalid_argument("Finite nonnegative error/defect required");
        double integral = growthIntegral(lipschitz, duration);
        if (initialError == 0 && defect == 0)
            return 0;
        return (initialError == 0 ? 0 : std::exp(lipschitz * duration) * initialError) +
               (defect == 0 ? 0 : integral * defect);
    }
    /** \brief Conditional midpoint-held input bound with uniform plant/input constants. */
    inline double midpointHoldErrorBound(double plantLipschitz, double inputLipschitz, double controlDerivativeBound,
                                         double hold, double duration)
    {
        if (!std::isfinite(inputLipschitz) || inputLipschitz < 0 || !std::isfinite(controlDerivativeBound) ||
            controlDerivativeBound < 0 || !std::isfinite(hold) || hold < 0)
            throw std::invalid_argument("Finite nonnegative hold/input bounds required");
        return defectErrorBound(0, inputLipschitz * controlDerivativeBound * hold / 2, plantLipschitz, duration);
    }
    /** \brief Certify positive clearance given uniform speed and trajectory-error bounds. */
    inline bool betweenSampleClearance(double sampledClearance, double speedBound, double sampleSpacing,
                                       double trajectoryErrorBound = 0)
    {
        if (!std::isfinite(sampledClearance) || !std::isfinite(speedBound) || speedBound < 0 ||
            !std::isfinite(sampleSpacing) || sampleSpacing < 0 || !std::isfinite(trajectoryErrorBound) ||
            trajectoryErrorBound < 0)
            throw std::invalid_argument("Finite clearance and nonnegative bounds required");
        return sampledClearance > speedBound * sampleSpacing / 2 + trajectoryErrorBound;
    }
}  // namespace ompl::base::residual

#endif
