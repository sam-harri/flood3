def build_adjacency_map(mesh: meshio.Mesh) -> Tuple[DefaultDict[int, Set[int]], Dict[int, Tuple[int, int]], Dict[Tuple[int, int], int]]:
    """
    Builds an adjacency map for hexahedral cells based on shared faces (4+ vertices).

    Args:
        mesh (meshio.Mesh): The mesh object.

    Returns:
        Tuple containing:
        - adjacency_map: defaultdict(set) where keys are global hex cell indices
                         and values are sets of adjacent global hex cell indices.
        - global_to_local: Dictionary mapping global hex index to (block_idx, local_idx).
        - local_to_global: Dictionary mapping (block_idx, local_idx) to global hex index.
    """
    print("  Building cell adjacency map...")
    points = mesh.points
    adjacency_map = defaultdict(set)
    # Using frozenset for face_nodes key handles node order implicitly and is hashable
    face_to_cells: DefaultDict[frozenset, List[int]] = defaultdict(list)
    global_to_local: Dict[int, Tuple[int, int]] = {}
    local_to_global: Dict[Tuple[int, int], int] = {}
    global_hex_idx = 0

    # Define hex faces based on VTK ordering
    hex_face_indices = [
        [0, 1, 2, 3], [4, 5, 6, 7],  # Bottom (-z), Top (+z) according to some conventions
        [0, 4, 7, 3], [1, 2, 6, 5],  # Left (-y), Right (+y)
        [0, 1, 5, 4], [3, 7, 6, 2]   # Back (-x), Front (+x)
    ]
    # Note: The exact face orientation (inward/outward normal) doesn't matter here,
    # only the set of vertices comprising the face. Using frozenset handles this.

    # --- Pass 1: Identify faces and the cells they belong to ---
    current_global_cell_offset = 0 # Track offset across all cell types
    for block_idx, cell_block in enumerate(mesh.cells):
        if not hasattr(cell_block, 'data') or cell_block.data is None: # Skip empty blocks
              continue
        num_cells_in_block = len(cell_block.data)
        if cell_block.type == "hexahedron":
            # print(f"    Processing hex block {block_idx} for adjacency ({num_cells_in_block} cells)...") # Verbose
            for local_idx, cell_node_indices in enumerate(cell_block.data):
                if len(cell_node_indices) != 8: continue # Skip malformed hex
                # Basic check for degenerate cells (all nodes same) - helps avoid issues
                if len(set(cell_node_indices)) < 8:
                    # print(f"Warning: Degenerate hex cell {global_hex_idx} (block {block_idx}, local {local_idx}) - fewer than 8 unique nodes. Skipping adjacency.") # Reduce verbosity
                    # Still increment global_hex_idx conceptually, but don't map or add faces
                    global_hex_idx += 1
                    continue

                current_global_hex_idx = global_hex_idx # Use separate counter for hexes
                global_to_local[current_global_hex_idx] = (block_idx, local_idx)
                local_to_global[(block_idx, local_idx)] = current_global_hex_idx

                for face_def in hex_face_indices:
                    # Get the actual point indices for this face
                    try:
                        face_nodes_list = [cell_node_indices[i] for i in face_def]
                        # Ensure face has enough unique nodes (at least 3 for non-degenerate plane)
                        if len(set(face_nodes_list)) >= 3:
                             face_nodes = frozenset(face_nodes_list) # Use frozenset as key
                             face_to_cells[face_nodes].append(current_global_hex_idx)
                        # else: print(f"Warning: Degenerate face in cell {current_global_hex_idx}. Skipping face.") # Reduce verbosity

                    except IndexError:
                        # print(f"Error: Node index out of bounds for cell {current_global_hex_idx} (block {block_idx}, local {local_idx}) when defining faces. Cell indices: {cell_node_indices}")
                        # This cell might be fundamentally broken, skip its face processing
                        break # Stop processing faces for this bad cell

                global_hex_idx += 1 # Increment only for valid hex cells processed

        # Update the offset for accurate global cell indexing if needed elsewhere
        current_global_cell_offset += num_cells_in_block


    # --- Pass 2: Build adjacency map from face sharing ---
    # print(f"    Found {len(face_to_cells)} unique potential faces associated with hex cells.") # Verbose
    adj_count = 0
    non_manifold_faces = 0
    for face_nodes, cell_indices in face_to_cells.items():
        # If exactly two cells share this face, they are adjacent
        if len(cell_indices) == 2:
            c1_global_idx, c2_global_idx = cell_indices[0], cell_indices[1]
             # Check if both cells still exist in global_to_local (might have been skipped if degenerate)
            if c1_global_idx in global_to_local and c2_global_idx in global_to_local:
                 adjacency_map[c1_global_idx].add(c2_global_idx)
                 adjacency_map[c2_global_idx].add(c1_global_idx)
                 adj_count += 1
        elif len(cell_indices) > 2:
            # This indicates a non-manifold edge/vertex where more than two cells meet at a face.
            # print(f"Warning: Face {set(face_nodes)} shared by {len(cell_indices)} cells: {cell_indices}. Non-manifold connection.") # Reduce verbosity
            non_manifold_faces += 1
            # Decide how to handle: either connect all pairs, or none. Connecting all is common.
            for i in range(len(cell_indices)):
                for j in range(i + 1, len(cell_indices)):
                    c1_global_idx, c2_global_idx = cell_indices[i], cell_indices[j]
                    if c1_global_idx in global_to_local and c2_global_idx in global_to_local:
                        adjacency_map[c1_global_idx].add(c2_global_idx)
                        adjacency_map[c2_global_idx].add(c1_global_idx)
                        # Don't increment adj_count here as it represents face pairs ideally
        # else: len(cell_indices) == 1 -> boundary face, no adjacency to add

    # print(f"  Adjacency map built. Found {adj_count} unique face connections between hex cells.")
    if non_manifold_faces > 0:
         print(f"  Warning: Encountered {non_manifold_faces} non-manifold faces (shared by >2 cells).")
    # print(f"  Total unique hex cells mapped for adjacency: {len(global_to_local)}")
    return adjacency_map, global_to_local, local_to_global
