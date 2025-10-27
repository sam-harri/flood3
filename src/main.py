from comp import load_mesh, hex_volumes, lambda2

if __name__ == "__main__":
    mesh = load_mesh("SZ_inst_converged_Re500.vtu")
    mesh = hex_volumes(mesh)
    mesh = lambda2(mesh)