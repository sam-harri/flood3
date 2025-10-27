import json
from collections import defaultdict
import meshio
import numpy as np
# Import matplotlib and seaborn only if plot_multi_volume_weighted_log_l2_kde is kept
# import matplotlib.pyplot as plt
# import seaborn as sns
import os
from typing import DefaultDict, List, Set, Tuple, Optional, Dict, Any
# from scipy import stats # No longer directly used in this simplified version

# --- Helper Function for JSON Output (Simplified Output) ---

def prepare_simplified_islands_for_json(islands_data: List[Dict]) -> List[Dict]:
    """
    Converts island data to a simplified JSON-compatible format,
    keeping only volume and centroid (if valid).

    Args:
        islands_data (List[Dict]): The list of raw island dictionaries.

    Returns:
        List[Dict]: A new list with simplified island data {'volume': float, 'centroid': list or None}.
    """
    json_compatible_islands = []
    for island in islands_data:
        simplified_island: Dict[str, Any] = {}

        # Include volume if it's valid
        if 'volume' in island and np.isfinite(island['volume']) and island['volume'] > 1e-15:
            simplified_island['volume'] = island['volume']
        else:
            continue # Skip islands with invalid or near-zero volume

        # Include centroid if it's valid
        centroid = island.get('centroid')
        if isinstance(centroid, np.ndarray) and np.all(np.isfinite(centroid)):
            simplified_island['centroid'] = centroid.tolist()
        else:
            simplified_island['centroid'] = None # Store None if centroid is invalid/NaN/missing

        # Only add if volume was valid
        json_compatible_islands.append(simplified_island)

    return json_compatible_islands


# --- Core Functions ---

def tet_volume(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Calculates the volume of a tetrahedron defined by four points (NumPy arrays).
    Uses the scalar triple product: Volume = 1/6 * |(p1-p0) . ((p2-p0) x (p3-p0))|
    https://www.vedantu.com/question-answer/find-the-volume-of-tetrahedron-whose-vertices-class-10-maths-cbse-5eedf688ccf1522a9847565b
    """
    v1 = p1 - p0
    v2 = p2 - p0
    v3 = p3 - p0
    # Using np.linalg.det is often more stable and concise for the scalar triple product
    try:
        matrix = np.vstack((v1, v2, v3))
        vol = np.abs(np.linalg.det(matrix)) / 6.0
    except np.linalg.LinAlgError:
         # Handle potential singular matrix (degenerate tetrahedron)
        vol = 0.0
    return vol

def hex_volume(coords: np.ndarray) -> float:
    """
    Calculates the volume of a hexahedron defined by its 8 vertex coordinates.
    Decomposes the hexahedron into 12 tetrahedra sharing the centroid.

    Args:
        coords (np.ndarray): An 8x3 array of vertex coordinates. Assumes VTK ordering.
                            7----6
                           /|   /|
                          4----5 |
                          | 3--|-2
                          |/   |/
                          0----1

    Returns:
        float: The volume of the hexahedron. Returns np.nan if input is invalid.
    """
    if not isinstance(coords, np.ndarray) or coords.shape != (8, 3):
        # print(f"Warning: hex_volume received invalid input shape {coords.shape if isinstance(coords, np.ndarray) else type(coords)}. Expected (8, 3).") # Reduce verbosity
        return np.nan # Return NaN for invalid input

    # Check for degenerate points (all points too close)
    if np.max(np.ptp(coords, axis=0)) < 1e-12: # Point-to-point range check
        # print("Warning: Degenerate hex cell (points too close). Volume set to 0.") # Reduce verbosity
        return 0.0

    try:
        centroid = np.mean(coords, axis=0)
        # VTK standard hexahedron vertex ordering for faces
        faces = [
            [0, 3, 2, 1], [4, 5, 6, 7], # Bottom, Top
            [0, 1, 5, 4], [1, 2, 6, 5], # Front, Right
            [2, 3, 7, 6], [3, 0, 4, 7]  # Back, Left
        ]
        total_volume = 0.0
        for face_indices in faces:
            p_idx0, p_idx1, p_idx2, p_idx3 = face_indices
            p0, p1, p2, p3 = coords[p_idx0], coords[p_idx1], coords[p_idx2], coords[p_idx3]
            # Tetrahedra using face triangles and centroid
            vol1 = tet_volume(centroid, p0, p1, p2)
            vol2 = tet_volume(centroid, p0, p2, p3)
            # Check for NaN or negative volumes from tet calculation (should be positive due to abs)
            if np.isnan(vol1) or vol1 < 0 or np.isnan(vol2) or vol2 < 0:
                 # print(f"Warning: Invalid tetrahedron volume encountered for hex ({vol1}, {vol2}). Skipping contributions.") # Reduce verbosity
                 continue # Skip adding these volumes
            total_volume += vol1
            total_volume += vol2

        # Final sanity check for the total volume
        if np.isnan(total_volume) or total_volume < 0:
            # print(f"Warning: Final hex volume is invalid ({total_volume}). Setting to NaN.") # Reduce verbosity
            return np.nan

        return total_volume
    except Exception as e:
        # print(f"Warning: Error during hex_volume calculation: {e}",) # Reduce verbosity
        return np.nan

def load_mesh(filepath: str) -> meshio.Mesh:
    """Loads a mesh from the specified file path using meshio."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: Input file not found at '{filepath}'")
    try:
        print(f"Loading mesh from '{filepath}'...")
        mesh = meshio.read(filepath)
        print("Mesh loaded successfully.")
        return mesh
    except Exception as e:
        raise RuntimeError(f"Error reading mesh file '{filepath}' with meshio: {e}")

def calculate_and_add_hex_volumes(mesh: meshio.Mesh) -> None:
    """
    Calculates the volume for each hexahedral cell in the mesh and adds it
    as cell data named 'cell_volume'. Modifies the mesh object in place.
    """
    points = mesh.points
    total_volume_mesh = 0.0
    hex_cell_count = 0
    found_hex_cells = False

    num_cell_blocks = len(mesh.cells)
    new_cell_volumes_list = [None] * num_cell_blocks # Prepare storage

    print("STEP: Calculating Hexahedral Cell Volumes...")
    for block_idx, cell_block in enumerate(mesh.cells):
        if cell_block.type == "hexahedron":
            found_hex_cells = True
            num_cells_in_block = len(cell_block.data)
            # print(f"  Processing hex block {block_idx} ({num_cells_in_block} cells)...") # Reduce verbosity
            hex_cell_count += num_cells_in_block
            block_cell_volumes = np.zeros(num_cells_in_block, dtype=float)

            for i, cell_indices in enumerate(cell_block.data):
                # Ensure indices are valid before accessing points
                if not all(idx < len(points) for idx in cell_indices):
                    #  print(f"Warning: Skipping cell {i} in hex block {block_idx} - invalid point index found in {cell_indices}. Max point index: {len(points)-1}. Setting volume to NaN.")
                     block_cell_volumes[i] = np.nan
                     continue
                if len(cell_indices) != 8:
                    # print(f"Warning: Skipping cell {i} in hex block {block_idx} - invalid indices count {len(cell_indices)}")
                    block_cell_volumes[i] = np.nan
                    continue
                try:
                    cell_coords = points[cell_indices]
                    volume = hex_volume(cell_coords)
                    # Assign calculated volume, hex_volume handles internal errors by returning NaN
                    block_cell_volumes[i] = volume
                    # Only sum valid, positive volumes for the total mesh volume report
                    if not np.isnan(volume) and volume > 0:
                        total_volume_mesh += volume
                except IndexError:
                    # This might be redundant if the initial index check is robust
                    # print(f"Warning: Index error getting coordinates for cell {i} in block {block_idx}. Indices: {cell_indices}. Max point index: {len(points)-1}. Setting volume to NaN.")
                    block_cell_volumes[i] = np.nan
                except Exception as e:
                    # print(f"Warning: Unexpected error calculating volume for cell {i} in block {block_idx}: {e}. Setting volume to NaN.")
                    block_cell_volumes[i] = np.nan

            new_cell_volumes_list[block_idx] = block_cell_volumes # Store results for this block

    if not found_hex_cells:
        print("  No hexahedral cell blocks found.")
    else:
        if not hasattr(mesh, 'cell_data') or mesh.cell_data is None:
            mesh.cell_data = {}
        mesh.cell_data['cell_volume'] = new_cell_volumes_list
        print(f"Added 'cell_volume' data. Total Mesh Volume (Valid Hex): {total_volume_mesh:.6e}")

def calculate_and_add_avg_l2(mesh: meshio.Mesh, l2_point_data_key: str = "L2") -> None:
    """
    Calculates the average L2 value for each hexahedral cell based on vertex data
    and adds it as cell data named 'avg_L2'. Modifies the mesh object in place.
    """
    # --- Input Validation ---
    if not hasattr(mesh, 'point_data') or l2_point_data_key not in mesh.point_data:
        raise KeyError(f"Error: L2 point data key '{l2_point_data_key}' not found in mesh.point_data. "
                       f"Available keys: {list(mesh.point_data.keys()) if hasattr(mesh, 'point_data') else 'None'}")

    l2_values = mesh.point_data[l2_point_data_key]
    if len(l2_values) != len(mesh.points):
        raise ValueError(f"Error: L2 point data array '{l2_point_data_key}' length ({len(l2_values)}) "
                         f"does not match number of points ({len(mesh.points)}).")
    # print(f"  Using L2 point data '{l2_point_data_key}' with shape {l2_values.shape}.") # Reduce verbosity
    if l2_values.ndim > 1 and l2_values.shape[1] > 1:
         print(f"  Warning: L2 point data has multiple components. Mean is calculated across all components per vertex before averaging over cell vertices.")

    print(f"STEP: Calculating Average Cell L2 from Point Data ('{l2_point_data_key}')...")
    hex_cell_count = 0
    found_hex_cells = False
    num_cell_blocks = len(mesh.cells)
    new_avg_l2_list = [None] * num_cell_blocks # Prepare storage

    for block_idx, cell_block in enumerate(mesh.cells):
        if cell_block.type == "hexahedron":
            found_hex_cells = True
            num_cells_in_block = len(cell_block.data)
            # print(f"  Processing hex block {block_idx} ({num_cells_in_block} cells)...") # Reduce verbosity
            hex_cell_count += num_cells_in_block
            block_avg_l2 = np.zeros(num_cells_in_block, dtype=float)

            for i, cell_indices in enumerate(cell_block.data):
                 # Ensure indices are valid before accessing L2 data
                if not all(idx < len(l2_values) for idx in cell_indices):
                    #  print(f"Warning: Skipping L2 calculation for cell {i} in hex block {block_idx} - invalid point index found in {cell_indices}. Max L2 index: {len(l2_values)-1}. Setting avg L2 to NaN.")
                     block_avg_l2[i] = np.nan
                     continue
                if len(cell_indices) != 8:
                    # print(f"Warning: Skipping cell {i} in hex block {block_idx} - invalid indices count {len(cell_indices)}")
                    block_avg_l2[i] = np.nan
                    continue
                try:
                    vertex_l2_values = l2_values[cell_indices]
                    # Check for NaNs in vertex data before averaging
                    if np.any(np.isnan(vertex_l2_values)):
                         # print(f"Warning: NaN found in L2 vertex values for cell {i} in block {block_idx}. Setting avg L2 to NaN.") # Reduce verbosity
                         avg_l2 = np.nan
                    else:
                         avg_l2 = np.mean(vertex_l2_values) # Handles multi-component L2
                    block_avg_l2[i] = avg_l2
                except IndexError:
                     # May be redundant due to initial index check
                    #  print(f"Warning: Index error fetching L2 data for cell {i} in block {block_idx}. Indices: {cell_indices}. Max L2 index: {len(l2_values)-1}. Setting avg L2 to NaN.")
                     block_avg_l2[i] = np.nan
                except Exception as e:
                    #  print(f"Warning: Unexpected error calculating avg L2 for cell {i} in block {block_idx}: {e}. Setting avg L2 to NaN.")
                     block_avg_l2[i] = np.nan

            new_avg_l2_list[block_idx] = block_avg_l2 # Store results for this block

    if not found_hex_cells:
        print("  No hexahedral cell blocks found.")
    else:
        if not hasattr(mesh, 'cell_data') or mesh.cell_data is None:
            mesh.cell_data = {} # Ensure cell_data exists
        mesh.cell_data['avg_L2'] = new_avg_l2_list
        print("Added 'avg_L2' data to mesh.")

# --- Adjacency and Island Counting Functions ---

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

def get_cell_centroid(mesh: meshio.Mesh, block_idx: int, local_idx: int) -> Optional[np.ndarray]:
    """Calculates the centroid of a specific cell."""
    try:
        cell_indices = mesh.cells[block_idx].data[local_idx]
        cell_coords = mesh.points[cell_indices]
        # Check for NaNs in coordinates before calculating mean
        if np.any(np.isnan(cell_coords)):
             # print(f"Warning: NaN coordinates found for cell (block {block_idx}, local {local_idx}). Centroid calculation skipped.") # Reduce verbosity
             return None
        return np.mean(cell_coords, axis=0)
    except (IndexError, AttributeError, TypeError):
        # print(f"Warning: Could not get centroid for cell (block {block_idx}, local {local_idx}).") # Reduce verbosity
        return None


def count_l2_islands(mesh: meshio.Mesh,
                     l2_threshold: float,
                     avg_l2_key: str = 'avg_L2',
                     volume_key: str = 'cell_volume'
                     ) -> Tuple[List[Dict], float, float]: # Return RAW islands, total island vol, total candidate vol
    """
    Counts connected "islands" of hexahedral cells where avg_L2 < threshold.
    Calculates total volume of candidate cells and total volume of found islands
    for verification. Returns RAW island data including sets and ndarrays.

    Args:
        mesh (meshio.Mesh): Mesh object with 'avg_L2' and 'cell_volume' cell data.
        l2_threshold (float): The upper bound (exclusive) for avg_L2 to be included.
        avg_l2_key (str): Key for average L2 cell data.
        volume_key (str): Key for cell volume data.

    Returns:
        Tuple containing:
        - islands_raw (List[Dict]): List where each dict represents an island (raw format).
        - total_island_volume (float): Sum of volumes of all cells in found islands.
        - total_candidate_volume (float): Sum of volumes of all cells initially below threshold.
    """
    # print(f"\nSTEP: Counting L2 islands with threshold < {l2_threshold:.2e}...") # Reduce verbosity for loop
    islands_raw: List[Dict] = [] # Return the raw data structure
    total_island_volume: float = 0.0
    total_candidate_volume: float = 0.0

    # --- Data Validation ---
    if not hasattr(mesh, 'cell_data') or not mesh.cell_data or \
       volume_key not in mesh.cell_data or avg_l2_key not in mesh.cell_data:
        print(f"  Error: Missing required cell data ('{volume_key}' or '{avg_l2_key}'). Cannot count islands.")
        return islands_raw, total_island_volume, total_candidate_volume

    cell_volumes_list = mesh.cell_data[volume_key]
    avg_l2_list = mesh.cell_data[avg_l2_key]

    if len(mesh.cells) != len(cell_volumes_list) or len(mesh.cells) != len(avg_l2_list):
         print("  Error: Mismatch between number of cell blocks and cell data lists.")
         return islands_raw, total_island_volume, total_candidate_volume

    # --- Build Adjacency ---
    try:
        adj_map, global_to_local, local_to_global = build_adjacency_map(mesh)
        if not global_to_local: # Check if any hex cells were mapped
            #  print("  No hexahedral cells found or mapped. Cannot count islands.")
             return islands_raw, total_island_volume, total_candidate_volume
    except Exception as e:
        print(f"  Error building adjacency map: {e}")
        return islands_raw, total_island_volume, total_candidate_volume

    # --- Identify Candidate Cells AND Calculate Total Candidate Volume ---
    candidate_cells: Set[int] = set() # Store global hex indices
    # print("  Identifying candidate cells (avg_L2 < threshold) and summing their volume...") # Reduce verbosity
    candidate_cell_count = 0
    for global_hex_idx, (block_idx, local_idx) in global_to_local.items():
        try:
            # Ensure block data exists and local index is valid
            if block_idx >= len(avg_l2_list) or avg_l2_list[block_idx] is None or \
               local_idx >= len(avg_l2_list[block_idx]) or \
               block_idx >= len(cell_volumes_list) or cell_volumes_list[block_idx] is None or \
               local_idx >= len(cell_volumes_list[block_idx]):
                continue

            l2_val = avg_l2_list[block_idx][local_idx]
            vol = cell_volumes_list[block_idx][local_idx]

            # Check if L2 is valid and below threshold
            if np.isfinite(l2_val) and l2_val < l2_threshold:
                candidate_cells.add(global_hex_idx)
                candidate_cell_count += 1
                # Add volume to total candidate volume IF valid and positive
                if np.isfinite(vol) and vol > 0:
                    total_candidate_volume += vol

        except (TypeError, IndexError, ValueError):
             continue # Skip cells where data can't be accessed

    if not candidate_cells:
        # print("  No cells found below the L2 threshold.") # Reduce verbosity
        return islands_raw, total_island_volume, total_candidate_volume # Return empty list and zero volumes
    # print(f"  Found {len(candidate_cells)} candidate cells with total valid volume: {total_candidate_volume:.6e}") # Reduce verbosity

    # --- Island Traversal (Iterative DFS using stack) ---
    visited_cells: Set[int] = set()
    island_id_counter = 0
    accumulated_island_volume = 0.0 # Separate accumulator for verification

    # print("  Searching for connected islands...") # Reduce verbosity
    for start_cell_global_idx in candidate_cells:
        if start_cell_global_idx in visited_cells:
            continue # Already part of a found island

        # Start of a new island
        island_id_counter += 1
        current_island_cells: Set[int] = set()
        current_island_volume: float = 0.0
        current_island_moment: np.ndarray = np.zeros(3) # For centroid calculation
        cell_count_in_island = 0

        stack: List[int] = [start_cell_global_idx]

        while stack:
            current_global_idx = stack.pop()

            # Skip if already visited OR if it somehow isn't a candidate anymore (shouldn't happen with this logic)
            if current_global_idx in visited_cells or current_global_idx not in candidate_cells:
                continue

            visited_cells.add(current_global_idx)
            current_island_cells.add(current_global_idx)
            cell_count_in_island += 1

            # Get cell volume and centroid for this island cell
            block_idx, local_idx = global_to_local[current_global_idx]
            vol = 0.0 # Default volume if error occurs
            centroid = None # Default centroid
            try:
                 # Data validity checked during candidate selection, but re-check indices just in case
                if block_idx < len(cell_volumes_list) and cell_volumes_list[block_idx] is not None and \
                   local_idx < len(cell_volumes_list[block_idx]):
                    raw_vol = cell_volumes_list[block_idx][local_idx]
                    # Use volume only if it's valid and positive for island stats
                    if np.isfinite(raw_vol) and raw_vol > 0:
                        vol = raw_vol
                        centroid = get_cell_centroid(mesh, block_idx, local_idx) # Get centroid only if vol is valid
            except (TypeError, IndexError, ValueError):
                pass # Keep vol=0, centroid=None

            # Accumulate valid volume and moment for the island
            if vol > 0: # Ensure we only add positive volume
                 current_island_volume += vol
                 accumulated_island_volume += vol # Add to verification sum
                 if centroid is not None and np.all(np.isfinite(centroid)):
                     current_island_moment += vol * centroid

            # Add valid neighbors to stack
            for neighbor_global_idx in adj_map.get(current_global_idx, set()):
                if neighbor_global_idx in candidate_cells and neighbor_global_idx not in visited_cells:
                    stack.append(neighbor_global_idx)

        # --- Finalize island properties ---
        island_centroid = np.full(3, np.nan) # Default to NaN
        if current_island_volume > 1e-15:
            if np.any(np.isfinite(current_island_moment)):
                 island_centroid = current_island_moment / current_island_volume

        # Append the RAW island data
        islands_raw.append({
            'id': island_id_counter,
            'volume': current_island_volume,
            'centroid': island_centroid, # Store as ndarray initially
            'cell_count': cell_count_in_island,
            'global_cell_indices': current_island_cells, # Store as set initially
        })

    # print(f"  Finished island search for threshold {l2_threshold:.2e}. Found {len(islands_raw)} islands.") # Reduce verbosity

    # --- Volume Verification ---
    # print(f"  Verification (Thresh={l2_threshold:.2e}): Candidates={total_candidate_volume:.6e}, Islands={accumulated_island_volume:.6e}") # Reduce verbosity
    if not np.isclose(total_candidate_volume, accumulated_island_volume, rtol=1e-6, atol=1e-9):
         print(f"  Warning: Volume mismatch for threshold {l2_threshold:.2e}! Candidates={total_candidate_volume:.6e}, Islands={accumulated_island_volume:.6e}")
    # else: print("  Volume check passed.") # Reduce verbosity

    total_island_volume = accumulated_island_volume

    return islands_raw, total_island_volume, total_candidate_volume


# --- Main Execution ---

if __name__ == "__main__":
    MESH_FILES = {
        "Re500": "Re500_SZ_L2Crit.vtu",
        "Re1000": "Re1000_SZ_L2Crit.vtu"
        # Add more mesh labels and file paths here if needed
    }
    L2_POINT_DATA_KEY = "L2" # Assumes the L2 data field name is consistent

    # Define the log10 thresholds for analysis
    LOG10_THRESHOLDS = np.linspace(5.0, 9.0, 20) # 10 thresholds between 1e5 and 10**(7.5)
    ACTUAL_THRESHOLDS = {log_t: 10**log_t for log_t in LOG10_THRESHOLDS}

    OUTPUT_JSON_FILE = "aggregated_island_data.json"
    OUTPUT_DIR = "island_results" # Keep this if needed for other outputs, but main data is aggregated

    os.makedirs(OUTPUT_DIR, exist_ok=True) # Ensure directory exists

    # --- Data Storage ---
    # Structure: all_results[mesh_label][log10_threshold] = {analysis_data}
    all_results: Dict[str, Dict[float, Dict[str, Any]]] = {}

    # --- Preprocess Meshes ---
    print("--- Preprocessing Meshes ---")
    processed_meshes: Dict[str, meshio.Mesh] = {}
    for mesh_label, filepath in MESH_FILES.items():
        try:
            print(f"\n--- Processing {mesh_label} ({filepath}) ---")
            mesh = load_mesh(filepath)
            calculate_and_add_hex_volumes(mesh)
            calculate_and_add_avg_l2(mesh, l2_point_data_key=L2_POINT_DATA_KEY)
            processed_meshes[mesh_label] = mesh
            all_results[mesh_label] = {} # Initialize results dict for this mesh
        except FileNotFoundError as e:
            print(f"Error loading {mesh_label}: {e}. Skipping this mesh.")
            continue
        except (KeyError, ValueError) as e:
             print(f"Error processing {mesh_label}: {e}. Skipping this mesh.")
             continue
        except Exception as e:
            print(f"Unexpected error processing {mesh_label}: {e}. Skipping this mesh.")
            import traceback
            traceback.print_exc()
            continue

    # --- Run Island Analysis Across Thresholds ---
    print("\n--- Running Island Analysis Across Thresholds ---")
    if not processed_meshes:
        print("No meshes were successfully processed. Exiting analysis.")
    else:
        for mesh_label, mesh in processed_meshes.items():
            print(f"\n--- Analyzing {mesh_label} ---")
            for log_thresh, thresh in ACTUAL_THRESHOLDS.items():
                print(f"  Threshold: {thresh:.2e} (log10={log_thresh:.2f})")
                try:
                    # Run island counting
                    islands_raw, total_vol_islands, total_vol_candidates = count_l2_islands(
                        mesh, thresh
                    )

                    # Prepare simplified data for JSON
                    islands_simplified = prepare_simplified_islands_for_json(islands_raw)

                    # Store results
                    all_results[mesh_label][log_thresh] = {
                        'threshold_value': thresh,
                        'island_count': len(islands_simplified),
                        'total_island_volume': total_vol_islands,
                        'total_candidate_volume': total_vol_candidates,
                        'islands': islands_simplified # Store simplified list
                    }
                except Exception as e:
                     print(f"  Error during island counting for threshold {thresh:.2e}: {e}")
                     # Store null/empty result to indicate failure for this threshold
                     all_results[mesh_label][log_thresh] = {
                         'threshold_value': thresh,
                         'island_count': None,
                         'total_island_volume': None,
                         'total_candidate_volume': None,
                         'islands': []
                     }

        # --- Save Aggregated Results to JSON ---
        print(f"\n--- Saving Aggregated Results ---")
        try:
            # Convert log10_threshold keys (float) to string for JSON compatibility
            all_results_json_safe = {}
            for mesh_label, thresh_data in all_results.items():
                all_results_json_safe[mesh_label] = {
                    str(log_t): data for log_t, data in thresh_data.items()
                }

            with open(OUTPUT_JSON_FILE, 'w') as f:
                json.dump(all_results_json_safe, f, indent=4)
            print(f"Aggregated island data saved to: {OUTPUT_JSON_FILE}")
        except IOError as e:
            print(f"  Error writing aggregated JSON file {OUTPUT_JSON_FILE}: {e}")
        except TypeError as e:
             print(f"  Error serializing aggregated results to JSON: {e}. Check data types.")