/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * GROMACS is free software; you can redistribute it and/or modify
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
 * Declarations for gmx espify.
 *
 * \author Yiqi Chen <yiqi.echo.chen@gmail.com>
 * \ingroup module_tools
 */

#ifndef GMX_TOOLS_ESPIFY_H
#define GMX_TOOLS_ESPIFY_H

#include "gromacs/commandline/cmdlineoptionsmodule.h"
#include "gromacs/libgromacs_export.h"

namespace gmx
{

//! Declares gmx espify
class EspifyInfo
{
public:
    //! Name of the module.
    static LIBGROMACS_EXPORT const char name[];
    //! Short description what the module does.
    static LIBGROMACS_EXPORT const char shortDescription[];
    //! Instantiatiates the module.
    static ICommandLineOptionsModulePointer create();
};

} // namespace gmx

#endif
