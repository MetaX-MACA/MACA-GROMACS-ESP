/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * The ESP parameter-selection logic follows the reference GROMACS-ESP
 * implementation (https://github.com/lu1and10/Ewald-Splitting-with-Prolates,
 * esp_dev branch) by Jiuyang Liang, Libin Lu, Alex Barnett,
 * Leslie Greengard and Shidong Jiang (Flatiron Institute, Simons
 * Foundation), licensed LGPL-2.1-or-later.
 *
 * GROMACS is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 2.1 of the License, or
 * (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * The license header can be found in the file COPYING in the root directory
 * of this project, and online at https://www.gnu.org/licenses/.
 */
/*! \internal \file
 * \brief
 * Shared ESP (prolate Ewald splitting) parameter selection helpers.
 *
 * Used by mdrun (runtime grid checks and recomputation) and by tools such as
 * gmx espify that convert PME settings to equivalent-accuracy ESP settings.
 *
 * \author Yiqi Chen <yiqi.echo.chen@gmail.com>
 *
 * \ingroup module_ewald
 */
#ifndef GMX_EWALD_ESP_PARAMETERS_H
#define GMX_EWALD_ESP_PARAMETERS_H

#include <cmath>

#include "gromacs/math/pswf.h"
#include "gromacs/utility/real.h"

namespace gmx
{

/*! \brief Oversampling factor for the ESP default Fourier grid spacing.
 *
 * The ESP default grid spacing is rcoulomb*pi/(u*get_prolate_c(ewald_rtol)).
 * The grid Nyquist frequency must oversample the band edge of the prolate
 * spread window; when it sits on the band edge, window aliasing leaks
 * directly into the physically relevant band and every measured (order, rtol)
 * combination fails its accuracy target. The values below reproduce the grid
 * spacings validated by force-error measurements against a converged
 * double-precision reference (fourierspacing ~0.18 nm at rcoulomb = 1 nm for
 * all orders; the required oversampling decreases with pme-order because a
 * wider spread window pushes its band edge further below the grid Nyquist
 * frequency).
 */
inline double espDefaultGridOversampling(const int pmeOrder, const double ewaldRtol)
{
    if (pmeOrder <= 4)
    {
        /* Order 4 is only sufficiently accurate around ewald-rtol = 5e-4 */
        return 1.70;
    }
    if (pmeOrder <= 6)
    {
        return 1.24;
    }
    /* Order 8 */
    return (ewaldRtol <= 1.0e-6) ? 1.06 : 1.24;
}

/*! \brief Oversampling factor for dense, strongly-charged systems (pure water,
 * ionic liquids) when selecting the ESP default Fourier grid spacing.
 *
 * In such systems the high-frequency force content at the band edge is huge,
 * and because the PSWF spread moduli decay to ~1e-6 at the grid Nyquist, the
 * solve's 1/moduli^2 factor amplifies any band-edge misfit by ~1e11. The only
 * measured-safe grids hug the band edge (Nyquist right above the rolloff);
 * grids that sample deep into the rolloff can produce ~1e-3 relative force
 * errors. 1.05 keeps the grid just above the band edge while leaving room for
 * calcFftGrid() rounding upward to the next allowed size. */
constexpr double c_espDenseSystemOversampling = 1.05;

/*! \brief Calibrated ESP default Fourier grid spacing (nm) for the given settings. */
inline double espDefaultGridSpacing(const double rcoulomb, const int pmeOrder, const double ewaldRtol)
{
    return rcoulomb * M_PI
           / (espDefaultGridOversampling(pmeOrder, ewaldRtol) * get_prolate_c(ewaldRtol));
}

/*! \brief ESP grid spacing (nm) recommended for dense, strongly-charged systems,
 * hugging the band edge (see c_espDenseSystemOversampling). */
inline double espDenseSystemGridSpacing(const double rcoulomb, const double ewaldRtol)
{
    return rcoulomb * M_PI / (c_espDenseSystemOversampling * get_prolate_c(ewaldRtol));
}

/*! \brief Minimal PME interpolation order that delivers \p ewaldRtol accuracy with ESP.
 *
 * From the calibrated (order, rtol) pairing rules (force-error measurements
 * against a converged double-precision reference): order 4 only suffices for
 * ewald-rtol around 5e-4 or looser, ewald-rtol <= 1e-5 needs at least
 * order 6, and ewald-rtol <= 1e-6 needs order 8.
 */
inline int espMinimalPmeOrder(const double ewaldRtol)
{
    if (ewaldRtol <= 1.0e-6)
    {
        return 8;
    }
    if (ewaldRtol <= 1.0e-5 || ewaldRtol < 4.5e-4)
    {
        return 6;
    }
    return 4;
}

/*! \brief Whether the (order, rtol) combination is valid for ESP, following the
 * fatal pairing rules enforced by mdrun: ewald-rtol <= 1e-5 requires at least
 * order 6, ewald-rtol <= 1e-6 requires order 8. Looser combinations are
 * accepted but may sit outside the validated accuracy range (see
 * espMinimalPmeOrder() for the recommended choice). */
inline bool espOrderRtolPairingIsValid(const int pmeOrder, const double ewaldRtol)
{
    if (ewaldRtol <= 1.0e-6)
    {
        return pmeOrder >= 8;
    }
    if (ewaldRtol <= 1.0e-5)
    {
        return pmeOrder >= 6;
    }
    return true;
}

/*! \brief Whether the combination is inside the range validated by force-error
 * measurements. mdrun only warns about such combinations. */
inline bool espOrderRtolPairingIsCalibrated(const int pmeOrder, const double ewaldRtol)
{
    if (!espOrderRtolPairingIsValid(pmeOrder, ewaldRtol))
    {
        return false;
    }
    /* Order 4 was only validated at ewald-rtol around 5e-4; the band
     * 2.5e-4 < ewald-rtol < 4.5e-4 is unfavorable for orders 4 and 6. */
    if (ewaldRtol > 2.5e-4 && ewaldRtol < 4.5e-4)
    {
        return false;
    }
    if (ewaldRtol >= 4.5e-4)
    {
        return pmeOrder <= 4;
    }
    /* ewald-rtol < 1e-5 is best served by order 8 */
    return pmeOrder >= espMinimalPmeOrder(ewaldRtol);
}

} // namespace gmx

#endif
