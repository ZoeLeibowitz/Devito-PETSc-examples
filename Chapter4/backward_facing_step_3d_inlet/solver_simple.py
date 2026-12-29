import os
import numpy as np

from devito import (Grid, TimeFunction, Function, Eq, Operator,
                    configuration, Derivative, switchconfig)
from devito.symbolics import retrieve_functions
from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

from subdomains import make_subdomains

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'

PetscInitialize()


# Each helper replaces the points that a stencil reaches beyond a boundary with their
# mirror image across it. A copy gives a zero normal derivative and a negated copy a
# zero value


def ghost_bottom(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    y = t.dimensions[-2]
    # The floor, or the top of the step in the inlet, is half a grid spacing below the
    # first u, w and phi points
    boundary = y
    mapper = {}
    for f in funcs:
        yind = f.indices[-2]
        if (yind - boundary).as_coeff_Mul()[0] < 0:
            mirror = f.subs({yind: 2*boundary - yind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name in ('u', 'w'):
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_top(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    y = t.dimensions[-2]
    # The roof is half a grid spacing above the last u, w and phi points
    boundary = y + y.spacing
    mapper = {}
    for f in funcs:
        yind = f.indices[-2]
        if (yind - boundary).as_coeff_Mul()[0] > 0:
            mirror = f.subs({yind: 2*boundary - yind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name in ('u', 'w'):
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_left(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    x = t.dimensions[-3]
    # The inflow, or the face of the step, is half a grid spacing left of the first v, w
    # and phi points
    boundary = x
    mapper = {}
    for f in funcs:
        xind = f.indices[-3]
        if (xind - boundary).as_coeff_Mul()[0] < 0:
            mirror = f.subs({xind: 2*boundary - xind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name in ('v', 'w'):
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_right(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    x = t.dimensions[-3]
    # The last u points are on the outflow, and the last v, w and phi points are half a
    # grid spacing before it
    boundary = x if t.name == 'u' else x + x.spacing
    mapper = {}
    for f in funcs:
        xind = f.indices[-3]
        if (xind - boundary).as_coeff_Mul()[0] > 0:
            mirror = f.subs({xind: 2*boundary - xind})
            if f.name in ('u', 'v', 'w'):
                mapper[f] = mirror
            if f.name == 'phi':
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_symmetry(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    z = t.dimensions[-1]
    # The symmetry plane is half a grid spacing before the first u, v and phi points
    boundary = z
    mapper = {}
    for f in funcs:
        zind = f.indices[-1]
        if (zind - boundary).as_coeff_Mul()[0] < 0:
            mirror = f.subs({zind: 2*boundary - zind})
            if f.name in ('u', 'v', 'phi'):
                mapper[f] = mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def ghost_side_wall(eq, t, subdomain=None):

    lhs, rhs = eq.args
    lhs = lhs._eval_at(t).evaluate
    rhs = rhs._eval_at(t).evaluate

    funcs = retrieve_functions(lhs - rhs)
    z = t.dimensions[-1]
    # The side wall is half a grid spacing after the last u, v and phi points
    boundary = z + z.spacing
    mapper = {}
    for f in funcs:
        zind = f.indices[-1]
        if (zind - boundary).as_coeff_Mul()[0] > 0:
            mirror = f.subs({zind: 2*boundary - zind})
            if f.name == 'phi':
                mapper[f] = mirror
            if f.name in ('u', 'v'):
                mapper[f] = -mirror
    return Eq(lhs.subs(mapper), rhs.subs(mapper), subdomain=subdomain)


def split_z(eq, t, subdomains):

    # eq on the three SubDomains that a part of the channel is split into in z. The first
    # is next to the symmetry plane and the last is next to the side wall
    first, middle, last = subdomains
    return [ghost_symmetry(eq, t, first),
            Eq(eq.lhs, eq.rhs, subdomain=middle),
            ghost_side_wall(eq, t, last)]


def duct(y, z, height, half_width):

    # Fully developed flow in a rectangular duct, with y measured from its floor and z
    # from its middle. It is not scaled
    k = np.pi*np.arange(1, 400, 2)/height
    y, z = y[:, None, None], z[None, :, None]
    # cosh(k*z)/cosh(k*half_width), written so that it does not overflow
    ratio = (np.exp(k*(z - half_width))*(1. + np.exp(-2.*k*z))
             / (1. + np.exp(-2.*k*half_width)))
    return (np.sin(k*y)*(1. - ratio)/k**3).sum(axis=-1)


def make_solver(nx, ny, nz, j_step, i_step, re, dt_val):

    # Adams-Bashforth 2 for convection, Crank-Nicolson for diffusion
    so = 2

    # Lengths are scaled by twice the inlet height h_in, so h_in = 0.5 and re is the
    # Reynolds number of Armaly et al. The top of the step is the node j_step in y and its
    # face is the node i_step in x, so the inlet channel is i_step cells long
    h_in = 0.5
    dy = h_in/(ny - 1 - j_step)
    # The step height
    h = j_step*dy

    # The channel is 30h long after the step and 36.735h wide. z goes from the symmetry
    # plane in the middle of it to the side wall
    dx = 30.*h/(nx - 1 - i_step)
    dz = (36.735*h/2.)/(nz - 1)
    x_extent = (nx - 1)*dx
    y_extent = h + h_in
    z_extent = 36.735*h/2.

    grid = Grid(shape=(nx, ny, nz), extent=(x_extent, y_extent, z_extent),
                dtype=np.float64)

    # The SubDomains of u, v, w and phi
    sd = make_subdomains(grid, i_step, j_step)

    x, y, z = grid.dimensions

    # The time step of u.dt, whose value is given to op.apply
    dt = grid.time_dim.spacing

    # AB2 needs u, v and w at time levels n and n-1
    time_order = 2

    u = TimeFunction(name='u', grid=grid, space_order=so, time_order=time_order,
                     staggered=(y, z))
    v = TimeFunction(name='v', grid=grid, space_order=so, time_order=time_order,
                     staggered=(x, z))
    w = TimeFunction(name='w', grid=grid, space_order=so, time_order=time_order,
                     staggered=(x, y))
    phi = Function(name='phi', grid=grid, space_order=so, staggered=(x, y, z))

    # The inflow at the u points above the step, fully developed flow in a duct with a
    # maximum of 1.5
    y_in = (np.arange(j_step, ny-1) + 0.5)*dy
    z_in = (np.arange(nz-1) + 0.5)*dz
    u_max = duct(np.array([h_in/2.]), np.array([0.]), h_in, z_extent)
    u_in = 1.5*duct(y_in - h, z_in, h_in, z_extent)/u_max
    profile = Function(name='profile', grid=grid, space_order=so, staggered=(y, z))
    profile.data[0, j_step:ny-1, :nz-1] = u_in

    # Convection in the conservative form. The zeroth order Derivatives average each
    # velocity to the cell centres, for uu, vv and ww, and to the middle of the cell
    # edges, for uv, uw and vw
    hx, hy, hz = x.spacing, y.spacing, z.spacing

    def flux(u, v, w):
        uu = Derivative(u, (x, 0), x0={x: x + hx/2})**2
        vv = Derivative(v, (y, 0), x0={y: y + hy/2})**2
        ww = Derivative(w, (z, 0), x0={z: z + hz/2})**2

        uv = Derivative(u, (y, 0), x0={y: y})*Derivative(v, (x, 0), x0={x: x})
        uw = Derivative(u, (z, 0), x0={z: z})*Derivative(w, (x, 0), x0={x: x})
        vw = Derivative(v, (z, 0), x0={z: z})*Derivative(w, (y, 0), x0={y: y})

        H_u = ((uu - uu.subs({x: x - hx}))/hx + (uv.subs({y: y + hy}) - uv)/hy
               + (uw.subs({z: z + hz}) - uw)/hz)
        H_v = ((uv.subs({x: x + hx}) - uv)/hx + (vv - vv.subs({y: y - hy}))/hy
               + (vw.subs({z: z + hz}) - vw)/hz)
        H_w = ((uw.subs({x: x + hx}) - uw)/hx + (vw.subs({y: y + hy}) - vw)/hy
               + (ww - ww.subs({z: z - hz}))/hz)
        return H_u, H_v, H_w

    # H_u on the outflow. H_u includes u*(du/dx + dv/dy + dw/dz), which is zero in the
    # channel. On the outflow du/dx = 0 is imposed, so u*(dv/dy + dw/dz) is left over. It
    # is subtracted here, which leaves v*du/dy + w*du/dz. In 2D this is not needed, since
    # v = 0 on the outflow
    def flux_outflow(u, v, w):
        H_u, _, _ = flux(u, v, w)
        vn = Derivative(v, (x, 0), x0={x: x})
        wn = Derivative(w, (x, 0), x0={x: x})
        return H_u - u*((vn.subs({y: y + hy}) - vn)/hy + (wn.subs({z: z + hz}) - wn)/hz)

    # The convective terms at time levels n and n-1
    H_u, H_v, H_w = flux(u, v, w)
    H_u_b, H_v_b, H_w_b = flux(u.backward, v.backward, w.backward)
    H_u_out = flux_outflow(u, v, w)
    H_u_out_b = flux_outflow(u.backward, v.backward, w.backward)

    # Diffusion, Crank-Nicolson
    diff_u = (1./(2.*re))*(u.laplace + u.forward.laplace)
    diff_v = (1./(2.*re))*(v.laplace + v.forward.laplace)
    diff_w = (1./(2.*re))*(w.laplace + w.forward.laplace)

    # The predictor
    eq_u_tent = Eq(u.dt, -(3./2.)*H_u + (1./2.)*H_u_b + diff_u)
    eq_u_out = Eq(u.dt, -(3./2.)*H_u_out + (1./2.)*H_u_out_b + diff_u)
    eq_v_tent = Eq(v.dt, -(3./2.)*H_v + (1./2.)*H_v_b + diff_v)
    eq_w_tent = Eq(w.dt, -(3./2.)*H_w + (1./2.)*H_w_b + diff_w)

    # Evaluated at the target phi, so the divergence is at the cell centres
    div = u.forward.dx + v.forward.dy + w.forward.dz

    eq_phi = Eq(phi.laplace, (1./dt)*div)

    # u (tent). It is prescribed on the inflow and on the face of the step
    bc_u_tent = [EssentialBC(u.forward, profile, subdomain=sd.u_inflow)]
    bc_u_tent += [EssentialBC(u.forward, 0, subdomain=sd.u_step_face)]

    # The inlet channel
    u_tent = split_z(ghost_bottom(eq_u_tent, u), u, sd.u_inlet_step)
    u_tent += split_z(eq_u_tent, u, sd.u_inlet_middle)
    u_tent += split_z(ghost_top(eq_u_tent, u), u, sd.u_inlet_roof)
    # Above the corner of the step
    u_tent += split_z(eq_u_tent, u, sd.u_face_high)
    u_tent += split_z(ghost_top(eq_u_tent, u), u, sd.u_face_roof)
    # The channel after the step
    u_tent += split_z(ghost_bottom(eq_u_tent, u), u, sd.u_floor)
    u_tent += split_z(eq_u_tent, u, sd.u_middle)
    u_tent += split_z(ghost_top(eq_u_tent, u), u, sd.u_roof)

    # u is an unknown on the outflow. Its equations there are multiplied by one half,
    # which keeps the matrix symmetric
    outflow_u = split_z(ghost_bottom(ghost_right(eq_u_out, u), u), u, sd.u_out_floor)
    outflow_u += split_z(ghost_right(eq_u_out, u), u, sd.u_out_middle)
    outflow_u += split_z(ghost_top(ghost_right(eq_u_out, u), u), u, sd.u_out_roof)
    u_tent += [Eq(0.5*eq.lhs, 0.5*eq.rhs, subdomain=eq.subdomain) for eq in outflow_u]

    u_tent_solve = petscsolve(u_tent + bc_u_tent, u.forward,
                              options_prefix='utent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # v (tent). It is zero on the roof, the floor and the top of the step
    bc_v_tent = [EssentialBC(v.forward, 0, subdomain=sd.v_top_wall)]
    bc_v_tent += [EssentialBC(v.forward, 0, subdomain=sd.v_bottom_wall)]
    bc_v_tent += [EssentialBC(v.forward, 0, subdomain=sd.v_step_top)]

    # The inlet channel
    v_tent = split_z(ghost_left(eq_v_tent, v), v, sd.v_in)
    v_tent += split_z(eq_v_tent, v, sd.v_inlet)
    # Next to the face of the step, and above it
    v_tent += split_z(ghost_left(eq_v_tent, v), v, sd.v_face_low)
    v_tent += split_z(eq_v_tent, v, sd.v_face_high)
    # The channel after the step
    v_tent += split_z(eq_v_tent, v, sd.v_middle)
    v_tent += split_z(ghost_right(eq_v_tent, v), v, sd.v_out)

    v_tent_solve = petscsolve(v_tent + bc_v_tent, v.forward,
                              options_prefix='vtent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # w (tent). It is zero on the symmetry plane and the side wall
    bc_w_tent = [EssentialBC(w.forward, 0, subdomain=sd.w_symmetry)]
    bc_w_tent += [EssentialBC(w.forward, 0, subdomain=sd.w_side_wall)]

    # The inflow
    w_tent = [ghost_bottom(ghost_left(eq_w_tent, w), w, sd.w_in_step)]
    w_tent += [ghost_left(eq_w_tent, w, sd.w_in_middle)]
    w_tent += [ghost_top(ghost_left(eq_w_tent, w), w, sd.w_in_roof)]
    # The inlet channel
    w_tent += [ghost_bottom(eq_w_tent, w, sd.w_inlet_step)]
    w_tent += [Eq(eq_w_tent.lhs, eq_w_tent.rhs, subdomain=sd.w_inlet_middle)]
    w_tent += [ghost_top(eq_w_tent, w, sd.w_inlet_roof)]
    # Next to the face of the step, and above it
    w_tent += [ghost_bottom(ghost_left(eq_w_tent, w), w, sd.w_face_floor)]
    w_tent += [ghost_left(eq_w_tent, w, sd.w_face_low)]
    w_tent += [Eq(eq_w_tent.lhs, eq_w_tent.rhs, subdomain=sd.w_face_high)]
    w_tent += [ghost_top(eq_w_tent, w, sd.w_face_roof)]
    # The channel after the step
    w_tent += [ghost_bottom(eq_w_tent, w, sd.w_floor)]
    w_tent += [Eq(eq_w_tent.lhs, eq_w_tent.rhs, subdomain=sd.w_middle)]
    w_tent += [ghost_top(eq_w_tent, w, sd.w_roof)]
    # Next to the outflow
    w_tent += [ghost_bottom(ghost_right(eq_w_tent, w), w, sd.w_out_floor)]
    w_tent += [ghost_right(eq_w_tent, w, sd.w_out_middle)]
    w_tent += [ghost_top(ghost_right(eq_w_tent, w), w, sd.w_out_roof)]

    w_tent_solve = petscsolve(w_tent + bc_w_tent, w.forward,
                              options_prefix='wtent_solve',
                              solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7})

    # phi, homogeneous Neumann on the walls, the inflow and the symmetry plane, and
    # phi = 0 on the outflow, so the system is not singular

    # The inflow
    eqs_phi = split_z(ghost_bottom(ghost_left(eq_phi, phi), phi), phi, sd.phi_in_step)
    eqs_phi += split_z(ghost_left(eq_phi, phi), phi, sd.phi_in_middle)
    eqs_phi += split_z(ghost_top(ghost_left(eq_phi, phi), phi), phi, sd.phi_in_roof)
    # The inlet channel
    eqs_phi += split_z(ghost_bottom(eq_phi, phi), phi, sd.phi_inlet_step)
    eqs_phi += split_z(eq_phi, phi, sd.phi_inlet_middle)
    eqs_phi += split_z(ghost_top(eq_phi, phi), phi, sd.phi_inlet_roof)
    # Next to the face of the step, and above it
    eqs_phi += split_z(ghost_bottom(ghost_left(eq_phi, phi), phi), phi, sd.phi_face_floor)
    eqs_phi += split_z(ghost_left(eq_phi, phi), phi, sd.phi_face_low)
    eqs_phi += split_z(eq_phi, phi, sd.phi_face_high)
    eqs_phi += split_z(ghost_top(eq_phi, phi), phi, sd.phi_face_roof)
    # The channel after the step
    eqs_phi += split_z(ghost_bottom(eq_phi, phi), phi, sd.phi_floor)
    eqs_phi += split_z(eq_phi, phi, sd.phi_middle)
    eqs_phi += split_z(ghost_top(eq_phi, phi), phi, sd.phi_roof)
    # Next to the outflow
    eqs_phi += split_z(ghost_bottom(ghost_right(eq_phi, phi), phi), phi, sd.phi_out_floor)
    eqs_phi += split_z(ghost_right(eq_phi, phi), phi, sd.phi_out_middle)
    eqs_phi += split_z(ghost_top(ghost_right(eq_phi, phi), phi), phi, sd.phi_out_roof)

    # petscsolve multiplies each equation by the volume of a cell, so the final div V
    # is dt/(dx*dy*dz) times the residual. This ksp_atol lets the solve stop once |div V|
    # is at most 1e-8 in every cell
    atol = 1e-8*dx*dy*dz/dt_val
    pressure_solve = petscsolve(eqs_phi, phi,
                                options_prefix='pressure_solve',
                                solver_parameters={'ksp_type': 'cg', 'ksp_rtol': 1e-7,
                                                   'ksp_atol': atol})

    # Velocity correction. Its stencil reaches ghost points only on the outflow, where it
    # uses phi = 0. The walls, the step, the inflow and the symmetry plane keep the values
    # imposed in the predictor
    update_u = [Eq(u.forward, u.forward - dt*phi.dx, subdomain=s)
                for s in (sd.update_u_channel, sd.update_u_face, sd.update_u_inlet)]
    update_u += [ghost_right(Eq(u.forward, u.forward - dt*phi.dx), u,
                             sd.update_u_outflow)]
    update_v = [Eq(v.forward, v.forward - dt*phi.dy, subdomain=s)
                for s in (sd.update_v_channel, sd.update_v_inlet)]
    update_w = [Eq(w.forward, w.forward - dt*phi.dz, subdomain=s)
                for s in (sd.update_w_channel, sd.update_w_inlet)]

    exprs = [u_tent_solve, v_tent_solve, w_tent_solve, pressure_solve]
    exprs += update_u + update_v + update_w

    with switchconfig(language='petsc'):
        op = Operator(exprs)

    rank = grid.comm.rank if configuration['mpi'] else 0

    # x is measured from the face of the step
    x_coord = np.linspace(0, x_extent, nx)
    x_coord -= x_coord[i_step]
    y_coord = np.linspace(0, y_extent, ny)
    z_coord = np.linspace(0, z_extent, nz)

    def run_to_steady_state(tol=1e-7, t_max=500., check_every=200, latest=None):

        # Start from the inflow profile along the whole channel, which is divergence
        # free, in all three time buffers
        u.data[:] = 0.
        u.data[:, :, j_step:ny-1, :nz-1] = u_in
        v.data[:] = 0.
        w.data[:] = 0.
        phi.data[:] = 0.

        max_steps = int(t_max/dt_val)
        n_slots = time_order + 1
        step = 0
        res = np.inf
        c = c_max = 0.
        history = []

        # Run in chunks until the steady state residual is below tol. The residual is the
        # largest change in u, v or w over the last time step, divided by the step
        while step < max_steps and res > tol:
            chunk = min(check_every, max_steps - step)
            op.apply(time_m=step, time_M=step + chunk - 1, dt=dt_val)
            step += chunk

            u_g = u.data_gather(rank=0)
            v_g = v.data_gather(rank=0)
            w_g = w.data_gather(rank=0)
            if rank == 0:
                # The last two time levels, at the points in the channel only
                new, prev = step % n_slots, (step - 1) % n_slots
                u_new, u_prev = (u_g[i][:, :ny-1, :nz-1] for i in (new, prev))
                v_new, v_prev = (v_g[i][:nx-1, :, :nz-1] for i in (new, prev))
                w_new, w_prev = (w_g[i][:nx-1, :ny-1, :] for i in (new, prev))
                res = max(np.abs(u_new - u_prev).max(), np.abs(v_new - v_prev).max(),
                          np.abs(w_new - w_prev).max())/dt_val

                # The Courant number, with the velocities averaged to the cell centres
                u_c = (u_new[:-1] + u_new[1:])/2
                v_c = (v_new[:, :-1] + v_new[:, 1:])/2
                w_c = (w_new[:, :, :-1] + w_new[:, :, 1:])/2
                c = (np.abs(u_c)*dt_val/dx + np.abs(v_c)*dt_val/dy
                     + np.abs(w_c)*dt_val/dz).max()
                c_max = max(c_max, c)
                history.append((step*dt_val, float(res), float(c)))
                print(f't={step*dt_val:.3f} step={step} residual={res:.3e} '
                      f'Courant={c:.3f}', flush=True)

                # The last two time levels, to look at the flow before the run ends
                if latest is not None:
                    np.savez(latest, u=u_new, v=v_new, w=w_new, u_prev=u_prev,
                             v_prev=v_prev, w_prev=w_prev, t=step*dt_val)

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

        info = dict(h=h, dt=dt_val, steps=step, t=step*dt_val, residual=float(res),
                    courant_max=float(c_max), history=history)
        return (x_coord, y_coord, z_coord, np.array(u_new), np.array(v_new),
                np.array(w_new), np.array(phi_g[:nx-1, :ny-1, :nz-1]), info)

    return run_to_steady_state
