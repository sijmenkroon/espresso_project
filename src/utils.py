import os
import numpy as np
import vtk
from vtkmodules.util import numpy_support
from tqdm import trange, tqdm
import time

def save_results(config, lbf, accumulator_forces, drag_forces, tensile_forces, tensile_vec_forces, added_bonds_per_step, accumulator_positions):
    shear = config["simulation"]["SHEAR"]
    loops = config["simulation"]["LOOPS"]
    save_VTK = config["simulation"]["SAVE_VTK"]
    BOX_Lx = config["geometry"]["BOX_Lx"]
    BOX_Ly = config["geometry"]["BOX_Ly"]
    BOX_Lz = config["geometry"]["BOX_Lz"]
    outdir = config["output"]["DIRECTORY"]
    AGRID  = config["geometry"]["AGRID"]

    os.makedirs(outdir, exist_ok=True)

    np.savez_compressed(os.path.join(outdir, "positions.npz"), positions=accumulator_positions.time_series())
    np.savez_compressed(os.path.join(outdir, "drag_forces.npz"), forces=drag_forces)
    np.savez_compressed(os.path.join(outdir, "forces.npz"), forces=accumulator_forces.time_series())
    np.savez_compressed(os.path.join(outdir, "tensile_forces.npz"), forces=tensile_forces)
    np.savez_compressed(os.path.join(outdir, "tensile_forces_vec.npz"), forces=tensile_vec_forces)
    np.savez_compressed(os.path.join(outdir, "added_bonds.npz"), bonds=added_bonds_per_step)

    u_pad = lb_nodes_with_z_ghosts(lbf, AGRID, BOX_Lz)
    print("[save] 3/4 Verifying interpolation against ESPResSo...", flush=True) 

    check_against_espresso(lbf, u_pad, AGRID, (BOX_Lx, BOX_Ly, BOX_Lz))

    print("[save] 4/4 Interpolating 3D profile and 2D fine plane...", flush=True)

    # Compute velocity profile
    step = 0.1
    x = np.arange(0., BOX_Lx + step, step) # (N,)
    y = np.arange(0., BOX_Ly + step, step) # (N,)
    z = np.arange(0., BOX_Lz + step, step) # (N,)
    # xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    # pos_grid = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()]).T
    # velocities = np.array([lbf.get_interpolated_velocity(pos = p) for p in pos_grid])
    # velocities_reshaped = velocities.reshape(len(x), len(y), len(z), 3)
    velocities_reshaped = interpolate_lb_grid(u_pad, x, y, z, AGRID)  # (len(x), len(y), len(z), 3)
    vx_only = velocities_reshaped[..., 0]
    z_avg_vx = vx_only.mean(axis=(0, 1))

    np.savez_compressed(os.path.join(outdir, "velocity_profile.npz"), z_avg_vx=z_avg_vx)

    # ----------------------------
    # new: one x–z plane at y = 4 (same style)
    # ----------------------------
    y_slice = int(BOX_Ly/2)
    step_fine = 0.01

    x_fine = np.arange(0., BOX_Lx + step_fine, step_fine)   # (Nx,)
    z_fine = np.arange(0., BOX_Lz + step_fine, step_fine)   # (Nz,)

    # xx2, zz2 = np.meshgrid(x_fine, z_fine, indexing='ij')   # both (Nx, Nz)
    # yy2 = np.full_like(xx2, y_slice, dtype=float)           # (Nx, Nz)

    # pos_plane = np.vstack([xx2.ravel(), yy2.ravel(), zz2.ravel()]).T  # (Nx*Nz, 3)
    # vel_plane = np.array([lbf.get_interpolated_velocity(pos = p) for p in pos_plane])

    # vel_plane_reshaped = vel_plane.reshape(len(x_fine), len(z_fine), 3)  # (Nx, Nz, 3)
    vel_plane_reshaped = interpolate_lb_grid(u_pad, x_fine, [y_slice], z_fine, AGRID)[:, 0] 
    vx_plane = vel_plane_reshaped[..., 0]                                # (Nx, Nz)

    np.savez_compressed(os.path.join(outdir, "velocity_plane_y4_step0p01.npz"),
            vx_plane=vx_plane)

    # save vti for visualization in paraview
    if save_VTK:
        velocities_reshaped = np.ascontiguousarray(velocities_reshaped)
        vel = np.reshape(velocities_reshaped, (-1, 3), order="F")  # (Nx*Ny*Nz, 3)
        vtk_vel = numpy_support.numpy_to_vtk(
        num_array=vel,
        deep=True,
        array_type=vtk.VTK_DOUBLE)
        vtk_vel.SetName("velocity")
        Nx, Ny, Nz, _ = velocities_reshaped.shape

        grid = vtk.vtkImageData()
        grid.SetDimensions(Nx, Ny, Nz)
        grid.SetSpacing(step, step, step)
        grid.SetOrigin(0.0, 0.0, 0.0)

        grid.GetPointData().SetVectors(vtk_vel)

        writer = vtk.vtkXMLImageDataWriter()
        vtk_path = os.path.join(outdir, "velocity_field.vti")
        writer.SetFileName(vtk_path)
        writer.SetInputData(grid)
        writer.Write()

    print(f"Simulation complete. Forces shape: {accumulator_forces.time_series().shape}")
    print(f"Positions shape: {accumulator_positions.time_series().shape}")
    print(f"Results saved in: {outdir}")

def save_velocity_field(config, lbf):
    shear = config["simulation"]["SHEAR"]
    loops = config["simulation"]["LOOPS"]
    BOX_Lx = config["geometry"]["BOX_Lx"]
    BOX_Ly = config["geometry"]["BOX_Ly"]
    BOX_Lz = config["geometry"]["BOX_Lz"]
    outdir = config["output"]["DIRECTORY"]
    AGRID  = config["geometry"]["AGRID"]

    os.makedirs(outdir, exist_ok=True)

    # --- bulk read of the LB field (+ z ghost layers), then verify against ESPResSo ---
    u_pad = lb_nodes_with_z_ghosts(lbf, AGRID, BOX_Lz)
    check_against_espresso(lbf, u_pad, AGRID, (BOX_Lx, BOX_Ly, BOX_Lz))

    # Compute velocity profile
    if config["geometry"]["SPHERE"]:
        step = 1
    if not config["geometry"]["SPHERE"]:
        step = 0.1
    x = np.arange(0., BOX_Lx + step, step) # (N,)
    y = np.arange(0., BOX_Ly + step, step) # (N,)
    z = np.arange(0., BOX_Lz + step, step) # (N,)
    # xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    # pos_grid = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()]).T
    # velocities = np.array([lbf.get_interpolated_velocity(pos = p) for p in pos_grid])
    # velocities_reshaped = velocities.reshape(len(x), len(y), len(z), 3)
    velocities_reshaped = interpolate_lb_grid(u_pad, x, y, z, AGRID)  # (len(x), len(y), len(z), 3)
    vx_only = velocities_reshaped[..., 0]
    z_avg_vx = vx_only.mean(axis=(0, 1))

    # np.savez_compressed(os.path.join(outdir, "velocity_profile.npz"), z_avg_vx=z_avg_vx)

    # ----------------------------
    # new: one x–z plane at y = 4 (same style)
    # ----------------------------
    if not config["geometry"]["SPHERE"]:
        y_slice = int(BOX_Ly/2)
        step_fine = 0.01
    
    if config["geometry"]["SPHERE"]:
        y_slice = int(BOX_Ly/2)
        step_fine = 0.1

    x_fine = np.arange(0., BOX_Lx + step_fine, step_fine)   # (Nx,)
    z_fine = np.arange(0., BOX_Lz + step_fine, step_fine)   # (Nz,)

    # xx2, zz2 = np.meshgrid(x_fine, z_fine, indexing='ij')   # both (Nx, Nz)
    # yy2 = np.full_like(xx2, y_slice, dtype=float)           # (Nx, Nz)

    # pos_plane = np.vstack([xx2.ravel(), yy2.ravel(), zz2.ravel()]).T  # (Nx*Nz, 3)
    # vel_plane = np.array([lbf.get_interpolated_velocity(pos = p) for p in pos_plane])

    # vel_plane_reshaped = vel_plane.reshape(len(x_fine), len(z_fine), 3)  # (Nx, Nz, 3)
    vel_plane_reshaped = interpolate_lb_grid(u_pad, x_fine, [y_slice], z_fine, AGRID)[:, 0]  # (Nx, Nz, 3)
    vx_plane = vel_plane_reshaped[..., 0]                                # (Nx, Nz)

    np.savez_compressed(os.path.join(outdir, "velocity_plane_y4_step0p01.npz"), vx_plane=vx_plane)

    # save vti for visualization in paraview
    velocities_reshaped = np.ascontiguousarray(velocities_reshaped)
    vel = np.reshape(velocities_reshaped, (-1, 3), order="F")  # (Nx*Ny*Nz, 3)
    vtk_vel = numpy_support.numpy_to_vtk(
    num_array=vel,
    deep=True,
    array_type=vtk.VTK_DOUBLE)
    vtk_vel.SetName("velocity")
    Nx, Ny, Nz, _ = velocities_reshaped.shape

    grid = vtk.vtkImageData()
    grid.SetDimensions(Nx, Ny, Nz)
    grid.SetSpacing(step, step, step)
    grid.SetOrigin(0.0, 0.0, 0.0)

    grid.GetPointData().SetVectors(vtk_vel)

    writer = vtk.vtkXMLImageDataWriter()
    vtk_path = os.path.join(outdir, "velocity_field.vti")
    writer.SetFileName(vtk_path)
    writer.SetInputData(grid)
    writer.Write()

    print(f"Results saved in: {outdir}")

def interpolate_lb_grid(u_pad, x, y, z, agrid, label="grid"):
    """Trilinear interpolation on the rectilinear grid x (Mx,) x y (My,) x z (Mz,).
    x,y periodic; z uses the ghost-padded array. Returns (Mx, My, Mz, 3)."""
    t0 = time.time()
    Nx, Ny, Nzp, _ = u_pad.shape
    sx = np.asarray(x, float) / agrid - 0.5
    sy = np.asarray(y, float) / agrid - 0.5
    sz = np.asarray(z, float) / agrid - 0.5
    fx, fy, fz = np.floor(sx), np.floor(sy), np.floor(sz)
    wx = (sx - fx)[:, None, None, None]                            # (Mx,1,1,1)
    wy = (sy - fy)[None, :, None, None]                            # (1,My,1,1)
    wz = (sz - fz)[None, None, :, None]                            # (1,1,Mz,1)
    i0 = fx.astype(int) % Nx;  i1 = (i0 + 1) % Nx
    j0 = fy.astype(int) % Ny;  j1 = (j0 + 1) % Ny
    k0 = np.clip(fz.astype(int) + 1, 0, Nzp - 2);  k1 = k0 + 1     # +1: ghost layer at index 0

    ux  = (1 - wx) * u_pad[i0]      + wx * u_pad[i1]               # (Mx, Ny, Nz+2, 3)
    uxy = (1 - wy) * ux[:, j0]      + wy * ux[:, j1]               # (Mx, My, Nz+2, 3)
    out = (1 - wz) * uxy[:, :, k0]  + wz * uxy[:, :, k1]           # (Mx, My, Mz, 3)
    if label:
        print(f"[interp] {label} {out.shape[:3]} interpolated in {time.time() - t0:.3f}s", flush=True)
    return out

def lb_nodes_with_z_ghosts(lbf, agrid, box_lz):
    """Bulk node velocities (Nx,Ny,Nz,3) padded with one ghost layer in z -> (Nx,Ny,Nz+2,3)."""
    t0 = time.time()
    print("[interp] Fetching bulk lbf[:,:,:].velocity...", flush=True)
    u = np.array(lbf[:, :, :].velocity, dtype=np.float64, copy=True)
    print(f"[interp] Bulk read {u.shape} done in {time.time() - t0:.3f}s", flush=True)

    Nx, Ny, Nz, _ = u.shape
    xc = (np.arange(Nx) + 0.5) * agrid
    yc = (np.arange(Ny) + 0.5) * agrid
    xy_pairs = [(i, j, xc[i], yc[j]) for i in range(Nx) for j in range(Ny)]

    def probe(z, tag):                                             # (Nx, Ny, 3)
        out = np.empty((Nx, Ny, 3), dtype=np.float64)
        for i, j, x_val, y_val in tqdm(xy_pairs, desc=f"[interp] Probe {tag} (z={z:.2f})"):
            out[i, j] = lbf.get_interpolated_velocity(pos=[x_val, y_val, z])
        return out

    # Wall node centers (k=0 and k=Nz-1)
    u[:, :, 0, :]  = probe(0.5 * agrid,          "wall_lo")
    u[:, :, -1, :] = probe(box_lz - 0.5 * agrid, "wall_hi")

    # Probe strictly inside the domain (0.25*agrid from each edge, avoiding z=0 and z=box_lz)
    ghost_lo = 4.0 * probe(0.25 * agrid,          "ghost_lo") - 3.0 * u[:, :, 0, :]
    ghost_hi = 4.0 * probe(box_lz - 0.25 * agrid, "ghost_hi") - 3.0 * u[:, :, -1, :]
    return np.concatenate([ghost_lo[:, :, None, :], u, ghost_hi[:, :, None, :]], axis=2)

def check_against_espresso(lbf, u_pad, agrid, box, n=300, seed=0):
    """Compare the vectorised result with lbf.get_interpolated_velocity on n random interior points."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.01, 0.99, size=(n, 3)) * np.asarray(box, float)
    ref = np.array([
        lbf.get_interpolated_velocity(pos=p)
        for p in tqdm(pts, desc="[interp] Verifying random points")
    ])
    mine = np.array([interpolate_lb_grid(u_pad, p[0:1], p[1:2], p[2:3], agrid, label=None)[0, 0, 0] for p in pts])
    err, scale = np.abs(mine - ref).max(), max(np.abs(ref).max(), 1e-30)
    status = "OK" if err <= 1e-9 * scale else "WARNING: MISMATCH"
    print(f"[interp check] {status}: max abs err = {err:.3e} (max |u| = {scale:.3e})", flush=True)
    return err <= 1e-9 * scale
