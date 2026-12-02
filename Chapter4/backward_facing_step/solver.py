import os
import numpy as np

from devito import (Grid, TimeFunction, Function, Eq, Operator,
                    configuration, SubDomain, Derivative, switchconfig)
from devito.symbolics import retrieve_functions
from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'

PetscInitialize()


# Each helper replaces the points that a stencil reaches beyond a boundary with their
# mirror image across it. A copy gives a zero normal derivative and a negated copy a
# zero value


def ghost_bottom(eq, t, subdomain):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    y = t.dimensions[-1]
    # The wall is half a grid spacing below the first u and phi points
    boundary = y
    mapper = {}
    for f in funcs:
        yind = f.indices[-1]
        if (yind - boundary).as_coeff_Mul()[0] < 0:
            mirror = f.subs({yind: 2*boundary - yind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name == 'u':
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_top(eq, t, subdomain):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    y = t.dimensions[-1]
    # The wall is half a grid spacing above the last u and phi points
    boundary = y + y.spacing
    mapper = {}
    for f in funcs:
        yind = f.indices[-1]
        if (yind - boundary).as_coeff_Mul()[0] > 0:
            mirror = f.subs({yind: 2*boundary - yind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name == 'u':
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_left(eq, t, subdomain):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    x = t.dimensions[-2]
    # The wall is half a grid spacing left of the first v and phi points
    boundary = x
    mapper = {}
    for f in funcs:
        xind = f.indices[-2]
        if (xind - boundary).as_coeff_Mul()[0] < 0:
            mirror = f.subs({xind: 2*boundary - xind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name == 'v':
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_right(eq, t, subdomain):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    x = t.dimensions[-2]
    # The last u points are on the outflow, and the last v and phi points are half a
    # grid spacing before it
    boundary = x if t.name == 'u' else x + x.spacing
    mapper = {}
    for f in funcs:
        xind = f.indices[-2]
        if (xind - boundary).as_coeff_Mul()[0] > 0:
            mirror = f.subs({xind: 2*boundary - xind})
            if f.name == 'u':
                mapper[f] = mirror
            if f.name in ('v', 'phi'):
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def make_solver(nx, ny, re):

    # Adams-Bashforth 2 for convection, Crank-Nicolson for diffusion
    so = 2

    # The channel is 30h long and 2h high, where h is the step height. Lengths are
    # scaled by 2h, so h = 0.5 and re is the Reynolds number of Armaly et al.
    h = 0.5
    x_extent = 30.*h
    y_extent = 2.*h
    dx = x_extent/(nx - 1)
    dy = y_extent/(ny - 1)

    # The top of the step is the node j_step, so ny must be odd
    assert ny % 2 == 1
    j_step = (ny - 1)//2

    class PhiTopLeft(SubDomain):
        name = 'phi_top_left'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('middle', ny-2, 1)}

    class PhiTopRow(SubDomain):
        name = 'phi_top_row'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 2), y: ('middle', ny-2, 1)}

    class PhiTopRight(SubDomain):
        name = 'phi_top_right'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', nx-2, 1), y: ('middle', ny-2, 1)}

    class PhiLeftColumn(SubDomain):
        name = 'phi_left_column'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('middle', 1, 2)}

    class PhiInterior(SubDomain):
        name = 'phi_interior'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 2), y: ('middle', 1, 2)}

    class PhiRightColumn(SubDomain):
        name = 'phi_right_column'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', nx-2, 1), y: ('middle', 1, 2)}

    class PhiBottomLeft(SubDomain):
        name = 'phi_bottom_left'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('left', 1)}

    class PhiBottomRow(SubDomain):
        name = 'phi_bottom_row'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 2), y: ('left', 1)}

    class PhiBottomRight(SubDomain):
        name = 'phi_bottom_right'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', nx-2, 1), y: ('left', 1)}

    class UOutflow(SubDomain):
        name = 'u_outflow'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('right', 1), y: ('middle', 1, 2)}

    class UOutflowBottom(SubDomain):
        name = 'u_outflow_bottom'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('right', 1), y: ('left', 1)}

    class UOutflowTop(SubDomain):
        name = 'u_outflow_top'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('right', 1), y: ('middle', ny-2, 1)}

    class UBottomRow(SubDomain):
        name = 'u_bottom_row'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 1), y: ('left', 1)}

    class UTopRow(SubDomain):
        name = 'u_top_row'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 1), y: ('middle', ny-2, 1)}

    class UStepFace(SubDomain):
        name = 'u_step_face'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('left', j_step)}

    class UInflow(SubDomain):
        name = 'u_inflow'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('middle', j_step, 1)}

    class UInterior(SubDomain):
        name = 'u_interior'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 1), y: ('middle', 1, 2)}

    class VRightColumn(SubDomain):
        name = 'v_right_column'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', nx-2, 1), y: ('middle', 1, 1)}

    class VInterior(SubDomain):
        name = 'v_interior'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('middle', 1, 2), y: ('middle', 1, 1)}

    class VTopWall(SubDomain):
        name = 'v_top_wall'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', nx-1), y: ('right', 1)}

    class VBottomWall(SubDomain):
        name = 'v_bottom_wall'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', nx-1), y: ('left', 1)}

    class VLeftColumn(SubDomain):
        name = 'v_left_column'
        def define(self, dimensions):
            x, y = dimensions
            return {x: ('left', 1), y: ('middle', 1, 1)}

    grid = Grid(shape=(nx, ny), extent=(x_extent, y_extent), dtype=np.float64)

    # SubDomains of phi
    phi_interior = PhiInterior(grid=grid)
    phi_top_row = PhiTopRow(grid=grid)
    phi_bottom_row = PhiBottomRow(grid=grid)
    phi_left_column = PhiLeftColumn(grid=grid)
    phi_right_column = PhiRightColumn(grid=grid)
    phi_top_left = PhiTopLeft(grid=grid)
    phi_top_right = PhiTopRight(grid=grid)
    phi_bottom_right = PhiBottomRight(grid=grid)
    phi_bottom_left = PhiBottomLeft(grid=grid)

    # SubDomains of u
    u_interior = UInterior(grid=grid)
    u_step_face = UStepFace(grid=grid)
    u_inflow = UInflow(grid=grid)
    u_outflow = UOutflow(grid=grid)
    u_outflow_bottom = UOutflowBottom(grid=grid)
    u_outflow_top = UOutflowTop(grid=grid)
    u_bottom_row = UBottomRow(grid=grid)
    u_top_row = UTopRow(grid=grid)

    # SubDomains of v
    v_interior = VInterior(grid=grid)
    v_bottom_wall = VBottomWall(grid=grid)
    v_top_wall = VTopWall(grid=grid)
    v_left_column = VLeftColumn(grid=grid)
    v_right_column = VRightColumn(grid=grid)

    x, y = grid.dimensions

    # The time step of u.dt, whose value is given to op.apply
    dt = grid.time_dim.spacing

    # AB2 needs u and v at time levels n and n-1
    time_order = 2

    u = TimeFunction(name='u', grid=grid, space_order=so, time_order=time_order, staggered=y)
    v = TimeFunction(name='v', grid=grid, space_order=so, time_order=time_order, staggered=x)
    phi = Function(name='phi', grid=grid, space_order=so, staggered=(x, y))

    # The parabolic inflow at the u points above the step, with a mean of 1 and a
    # maximum of 1.5
    y_in = (np.arange(j_step, ny-1) + 0.5)*dy
    u_in = 6.*(y_in - h)*(2.*h - y_in)/h**2
    profile = Function(name='profile', grid=grid, space_order=so, staggered=y)
    profile.data[0, j_step:ny-1] = u_in

    # Convection in the conservative form. The zeroth order Derivatives average each
    # velocity to the cell centres (uc, vc) and to the nodes (un, vn)
    hx, hy = x.spacing, y.spacing

    def flux(u, v):
        uc = Derivative(u, (x, 0), x0={x: x + hx/2})
        vc = Derivative(v, (y, 0), x0={y: y + hy/2})
        un = Derivative(u, (y, 0), x0={y: y})
        vn = Derivative(v, (x, 0), x0={x: x})
        uu, vv, uv = uc**2, vc**2, un*vn
        H_u = (uu - uu.subs({x: x - hx}))/hx + (uv.subs({y: y + hy}) - uv)/hy
        H_v = (uv.subs({x: x + hx}) - uv)/hx + (vv - vv.subs({y: y - hy}))/hy
        return H_u, H_v

    # The convective terms at time levels n and n-1
    H_u, H_v = flux(u, v)
    H_u_b, H_v_b = flux(u.backward, v.backward)

    # Diffusion, Crank-Nicolson
    diff_u = (1./(2.*re))*(u.dx2 + u.dy2) + (1./(2.*re))*(u.forward.dx2 + u.forward.dy2)
    diff_v = (1./(2.*re))*(v.dx2 + v.dy2) + (1./(2.*re))*(v.forward.dx2 + v.forward.dy2)

    # The predictor
    eq_u_tent = Eq(u.dt, -(3./2.)*H_u + (1./2.)*H_u_b + diff_u, subdomain=u_interior)
    eq_v_tent = Eq(v.dt, -(3./2.)*H_v + (1./2.)*H_v_b + diff_v, subdomain=v_interior)

    # Evaluated at the target phi, so the divergence is at the cell centres
    div = u.forward.dx + v.forward.dy

    eq_phi = Eq(phi.laplace, (1./dt)*div, subdomain=phi_interior)

    # u BCs (tent)
    bc_u_tent = [EssentialBC(u.forward, profile, subdomain=u_inflow)]
    bc_u_tent += [EssentialBC(u.forward, 0, subdomain=u_step_face)]
    bc_u_tent += [ghost_bottom(eq_u_tent, u, subdomain=u_bottom_row)]
    bc_u_tent += [ghost_top(eq_u_tent, u, subdomain=u_top_row)]

    # u is an unknown on the outflow. Its equations there are multiplied by one half,
    # which keeps the matrix symmetric
    outflow_u = [ghost_right(eq_u_tent, u, u_outflow)]
    outflow_u += [ghost_right(ghost_bottom(eq_u_tent, u, u_outflow_bottom), u, u_outflow_bottom)]
    outflow_u += [ghost_right(ghost_top(eq_u_tent, u, u_outflow_top), u, u_outflow_top)]
    bc_u_tent += [Eq(0.5*eq.lhs, 0.5*eq.rhs, subdomain=eq.subdomain) for eq in outflow_u]

    u_tent_solve = petscsolve([eq_u_tent] + bc_u_tent, u.forward,
                              options_prefix='utent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # v BCs (tent)
    bc_v_tent = [EssentialBC(v.forward, 0, subdomain=v_top_wall)]
    bc_v_tent += [EssentialBC(v.forward, 0, subdomain=v_bottom_wall)]
    bc_v_tent += [ghost_left(eq_v_tent, v, subdomain=v_left_column)]
    bc_v_tent += [ghost_right(eq_v_tent, v, subdomain=v_right_column)]

    v_tent_solve = petscsolve([eq_v_tent] + bc_v_tent, v.forward,
                              options_prefix='vtent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # phi BCs, homogeneous Neumann on the walls and the inflow, and phi = 0 on the
    # outflow, so the system is not singular
    bc_phi = [ghost_left(ghost_top(eq_phi, phi, phi_top_left), phi, phi_top_left)]
    bc_phi += [ghost_top(eq_phi, phi, phi_top_row)]
    bc_phi += [ghost_right(ghost_top(eq_phi, phi, phi_top_right), phi, phi_top_right)]
    bc_phi += [ghost_left(eq_phi, phi, phi_left_column)]
    bc_phi += [ghost_right(eq_phi, phi, phi_right_column)]
    bc_phi += [ghost_bottom(eq_phi, phi, phi_bottom_row)]
    bc_phi += [ghost_right(ghost_bottom(eq_phi, phi, phi_bottom_right), phi, phi_bottom_right)]
    bc_phi += [ghost_left(ghost_bottom(eq_phi, phi, phi_bottom_left), phi, phi_bottom_left)]

    pressure_solve = petscsolve([eq_phi] + bc_phi, phi,
                                options_prefix='pressure_solve',
                                solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # Velocity correction. Its stencil reaches ghost points only on the outflow, where it
    # uses phi = 0. The walls, the step face and the inflow keep the values imposed in
    # the predictor
    update_u = [Eq(u.forward, u.forward - dt*phi.dx, subdomain=s)
                for s in (u_interior, u_bottom_row, u_top_row)]
    update_u += [ghost_right(Eq(u.forward, u.forward - dt*phi.dx), u, s)
                 for s in (u_outflow, u_outflow_bottom, u_outflow_top)]
    update_v = [Eq(v.forward, v.forward - dt*phi.dy, subdomain=s)
                for s in (v_interior, v_left_column, v_right_column)]

    exprs = [u_tent_solve, v_tent_solve, pressure_solve] + update_u + update_v

    with switchconfig(language='petsc'):
        op = Operator(exprs)

    rank = grid.comm.rank if configuration['mpi'] else 0

    x_coord = np.linspace(0, x_extent, nx)
    y_coord = np.linspace(0, y_extent, ny)

    def run_to_steady_state(dt_val, tol=1e-7, t_max=500., check_every=200):

        # Start from the inflow profile along the whole channel, which is divergence
        # free, in all three time buffers
        u.data[:] = 0.
        u.data[:, :, j_step:ny-1] = u_in
        v.data[:] = 0.
        phi.data[:] = 0.

        max_steps = int(t_max/dt_val)
        n_slots = time_order + 1
        step = 0
        res = np.inf
        c = c_max = 0.
        history = []

        # Run in chunks until the steady state residual is below tol. The residual is the
        # largest change in u or v over the last time step, divided by the step
        while step < max_steps and res > tol:
            chunk = min(check_every, max_steps - step)
            op.apply(time_m=step, time_M=step + chunk - 1, dt=dt_val)
            step += chunk

            u_g = u.data_gather(rank=0)
            v_g = v.data_gather(rank=0)
            if rank == 0:
                # The last two time levels, at the points in the channel only
                new, prev = step % n_slots, (step - 1) % n_slots
                u_new, u_prev = u_g[new][:, :ny-1], u_g[prev][:, :ny-1]
                v_new, v_prev = v_g[new][:nx-1, :], v_g[prev][:nx-1, :]
                res = max(np.abs(u_new - u_prev).max(),
                          np.abs(v_new - v_prev).max())/dt_val

                # The Courant number, with u and v averaged to the cell centres
                u_c = (u_new[:-1, :] + u_new[1:, :])/2
                v_c = (v_new[:, :-1] + v_new[:, 1:])/2
                c = (np.abs(u_c)*dt_val/dx + np.abs(v_c)*dt_val/dy).max()
                c_max = max(c_max, c)
                history.append((step*dt_val, float(res), float(c)))
                print(f't={step*dt_val:.3f} step={step} residual={res:.3e} '
                      f'Courant={c:.3f}', flush=True)

            # Every rank needs these to decide whether to stop
            if configuration['mpi']:
                res, c = grid.comm.bcast((res, c), root=0)

            # A solution that blows up can stop changing, so the residual alone would
            # not catch it. This also catches NaNs
            if not c < 1.:
                raise RuntimeError(f'Courant number {c:.3g} at step {step}, '
                                   'try a smaller time step')

        phi_g = phi.data_gather(rank=0)
        if rank != 0:
            return None

        info = dict(dt=dt_val, steps=step, t=step*dt_val, residual=float(res),
                    courant_max=float(c_max), history=history)
        return (x_coord, y_coord, np.array(u_new), np.array(v_new),
                np.array(phi_g[:nx-1, :ny-1]), info)

    return run_to_steady_state
