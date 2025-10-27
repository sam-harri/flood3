import meshio
import numpy as np
from pathlib import Path
import logging
from collections import defaultdict
from typing import DefaultDict, Dict, List, Set, Tuple

def load_mesh(filepath: str) -> meshio.Mesh:
    """Loads a mesh from the specified file path using meshio."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {filepath}")
    
    try:
        return meshio.read(filepath)
    except Exception as e:
        raise RuntimeError(f"Error reading mesh file '{filepath}': {e}")

def _tet_volume(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculate volume of a single tetrahedron using scalar triple product."""
    v1 = p1 - p0
    v2 = p2 - p0
    v3 = p3 - p0
    try:
        # Scalar triple product: |v1 · (v2 × v3)| / 6
        matrix = np.vstack((v1, v2, v3))
        return np.abs(np.linalg.det(matrix)) / 6.0
    except np.linalg.LinAlgError:
        # most likely error (or only?) is the points are all in the same plane so there is no volume
        raise RuntimeError("Error calculating tetrahedron volume (points maybe coplanar): (p0, p1, p2, p3) = ({p0}, {p1}, {p2}, {p3})")

def _hex_volume(coords: np.ndarray) -> float:
    """
    Calculates the volume of a single hexahedron by decomposing into 6 pentahedra,
    which are then deocomposed into 2 tetrahedra each, for a total of 12 tetrahedra.
    Each face of the hexahedron's faces is connected to the center of the hexahedron to create the pentahedra,
    and then each pentahedron is decomposed into 2 tetrahedra by splitting each quad face into two triangles,
    """
    if coords.shape != (8, 3):
        raise ValueError(f"Expected coords for hexahedron to have shape (8, 3), got {coords.shape}")
    
    centroid = np.mean(coords, axis=0)
    # VTK standard hexahedron face definitions
    faces = [
        [0, 3, 2, 1], [4, 5, 6, 7],  # bottom, top
        [0, 1, 5, 4], [1, 2, 6, 5],  # front, right
        [2, 3, 7, 6], [3, 0, 4, 7]   # back, left
    ]
    
    total_volume = 0.0
    for face_indices in faces:
        p0, p1, p2, p3 = [coords[i] for i in face_indices]
        # split each quad face into two triangles, each with centroid
        vol1 = _tet_volume(centroid, p0, p1, p2)
        vol2 = _tet_volume(centroid, p0, p2, p3)
            
        total_volume += vol1 + vol2
    
    return total_volume

AdjacencyMap = DefaultDict[int, Set[int]]
GlobalToLocal = Dict[int, Tuple[int, int]]
LocalToGlobal = Dict[Tuple[int, int], int]
def build_adjacency_map(mesh: meshio.Mesh) -> Tuple[AdjacencyMap, GlobalToLocal, LocalToGlobal]:
    """
    Builds adjacency map for hexahedral cells based on shared faces.
    
    Algorithm:
    1. For each hex cell, extract its 6 faces (quads)
    2. Map each face to the cells that share it
    3. Cells sharing a face are adjacent
    """
    # Map<CellIdx, Set<CellIdx>>, this is what we're building and returning
    # maps a cell index to the set of cell indexes that it shares a full face with
    # the Set that it maps to will contain at most 6 cell indexes, 1 for each face
    adjacency_map = defaultdict(set)

    # Map<Set<VertexIdx>, Set<CellIdx>>
    # maps the set of vertex indices that together define a face, to set of cell indexes that share that face
    # the set that it maps to will contain at most 2 cell indexes, since a face can only be shared by 2 cells
    face_to_cells: DefaultDict[frozenset, list] = defaultdict(list)


    # Map<GlobalCellIdx, (BlockIdx, LocalCellIdx)>
    # maps a global cell index to the block index and local cell index
    # need this since there can be multiple blocks of cells in the mesh
    global_to_local: Dict[int, Tuple[int, int]] = {}

    # Map<(BlockIdx, LocalCellIdx), GlobalCellIdx>
    # opposite of global_to_local, so that we can go from the local cell index to the global cell index
    local_to_global: Dict[Tuple[int, int], int] = {}
    global_hex_idx = 0
    
    # VTK standard hexahedron face definitions, use for face extraction
    faces = [
        [0, 3, 2, 1], [4, 5, 6, 7],  # bottom, top
        [0, 1, 5, 4], [1, 2, 6, 5],  # front, right
        [2, 3, 7, 6], [3, 0, 4, 7]   # back, left
    ]
    
    # first pass to map faces to cells
    for block_idx, cell_block in enumerate(mesh.cells):
        if cell_block.type != "hexahedron":
            raise ValueError(f"Cell block {block_idx} is not a hexahedron (which is the only type supported), it is a {cell_block.type}")
            
        # we go through the cells in the block
        for local_idx, cell_indices in enumerate(cell_block.data):            
            # assign a global cell index to the cell
            current_global_hex_idx = global_hex_idx
            # and update the mappings
            global_to_local[current_global_hex_idx] = (block_idx, local_idx)
            local_to_global[(block_idx, local_idx)] = current_global_hex_idx
            
            # then for each face of the cell
            for face_def in faces:
                # create the set of vertices that define it
                face_nodes = frozenset(cell_indices[i] for i in face_def)
                # and add the mapping of that set of vertices to the cell index
                face_to_cells[face_nodes].append(current_global_hex_idx)
            
            global_hex_idx += 1
    
    # for each face, there should be exactly two cells that share it (except for wall cells)
    for face_nodes, cell_indices in face_to_cells.items():

        if len(cell_indices) == 2:
            c1, c2 = cell_indices[0], cell_indices[1]
            # create the adjacency mapping from cell1 to cell2 and vice versa
            adjacency_map[c1].add(c2)
            adjacency_map[c2].add(c1)
        elif len(cell_indices) == 1:
            # this is a wall cell, so we don't need to add any adjacency
            pass
        else:
            raise ValueError(f"Face {face_nodes} is shared by {len(cell_indices)} cells, expected 2. something went crazy wrong :(")
    
    logging.info(f"Built adjacency map for {len(global_to_local)} hex cells")
    return adjacency_map, global_to_local, local_to_global

def hex_volumes(mesh: meshio.Mesh) -> meshio.Mesh:
    """Calculates volumes for each hexahedral cell and adds as cell data."""
    points = mesh.points
    total_volume = 0.0
    hex_count = 0
    
    cell_volumes_list = [None] * len(mesh.cells)
    
    for block_idx, cell_block in enumerate(mesh.cells):
        if cell_block.type != "hexahedron":
            raise ValueError(f"Cell block {block_idx} is not a hexahedron (which is the only type supported), it is a {cell_block.type}")
        num_cells = len(cell_block.data)
        hex_count += num_cells
        block_volumes = np.zeros(num_cells, dtype=float)
        
        for i, cell_indices in enumerate(cell_block.data):
            cell_coords = points[cell_indices]
            volume = _hex_volume(cell_coords)
            block_volumes[i] = volume
            
            if not np.isnan(volume) and volume > 0:
                total_volume += volume
        
        cell_volumes_list[block_idx] = block_volumes

    mesh.cell_data['cell_volume'] = cell_volumes_list
    logging.info(f"Added cell volumes. Found {hex_count} hex cells, total volume: {total_volume:.6e}")
    
    return mesh

def lambda2(mesh: meshio.Mesh, l2_point_data_key: str = "L2") -> meshio.Mesh:
    """Calculates average L2 value for each hexahedral cell and adds as cell data."""
    
    l2_values = mesh.point_data[l2_point_data_key]
    
    hex_count = 0
    cell_avg_l2_list = [None] * len(mesh.cells)
    
    for block_idx, cell_block in enumerate(mesh.cells):
        if cell_block.type != "hexahedron":
            raise ValueError(f"Cell block {block_idx} is not a hexahedron (which is the only type supported), it is a {cell_block.type}")
        
        num_cells = len(cell_block.data)
        hex_count += num_cells
        block_avg_l2 = np.zeros(num_cells, dtype=float)
        
        for i, cell_indices in enumerate(cell_block.data):
            vertex_l2_values = l2_values[cell_indices]
            # average l2 across all 8 vertices of the cell
            block_avg_l2[i] = np.mean(vertex_l2_values)
        
        cell_avg_l2_list[block_idx] = block_avg_l2

    mesh.cell_data['avg_L2'] = cell_avg_l2_list
    logging.info(f"Added avg_L2 data for {hex_count} hex cells")
    
    return mesh


def count_l2_islands(mesh: meshio.Mesh, 
                     l2_threshold: float,
                     avg_l2_key: str = 'avg_L2',
                     volume_key: str = 'cell_volume') -> Tuple[List[Dict], float, float]:
    """
    Counts connected "islands" of hexahedral cells where avg_L2 < threshold.
    
    Algorithm:
    1. Identify candidate cells (avg_L2 < threshold)
    2. Use BFS to find connected groups of candidates
    3. Calculate volume-weighted centroids for each island
    """
    cell_volumes_list = mesh.cell_data[volume_key]
    avg_l2_list = mesh.cell_data[avg_l2_key]
    
    # Build adjacency map
    adj_map, global_to_local, local_to_global = build_adjacency_map(mesh)
    
    # Find candidate cells (avg_L2 < threshold)
    candidate_cells: Set[int] = set()
    total_candidate_volume = 0.0
    
    for global_hex_idx, (block_idx, local_idx) in global_to_local.items():
        l2_val = avg_l2_list[block_idx][local_idx]
        vol = cell_volumes_list[block_idx][local_idx]
        
        if np.isfinite(l2_val) and l2_val < l2_threshold:
            candidate_cells.add(global_hex_idx)
            if np.isfinite(vol) and vol > 0:
                total_candidate_volume += vol
    
    if not candidate_cells:
        return [], 0.0, 0.0
    
    # BFS traversal to find islands
    visited_cells: Set[int] = set()
    islands: List[Dict] = []
    island_id_counter = 0
    total_island_volume = 0.0
    
    for start_cell in candidate_cells:
        if start_cell in visited_cells:
            continue
        
        # Start new island
        island_id_counter += 1
        current_island_cells: Set[int] = set()
        current_island_volume = 0.0
        current_island_moment = np.zeros(3)  # For volume-weighted centroid
        
        stack = [start_cell]
        
        while stack:
            current_cell = stack.pop()
            
            if current_cell in visited_cells or current_cell not in candidate_cells:
                continue
            
            visited_cells.add(current_cell)
            current_island_cells.add(current_cell)
            
            # Get cell properties
            block_idx, local_idx = global_to_local[current_cell]
            vol = cell_volumes_list[block_idx][local_idx]
            
            if np.isfinite(vol) and vol > 0:
                current_island_volume += vol
                total_island_volume += vol
                
                # Calculate centroid and add to moment
                cell_indices = mesh.cells[block_idx].data[local_idx]
                cell_coords = mesh.points[cell_indices]
                centroid = np.mean(cell_coords, axis=0)
                current_island_moment += vol * centroid
            
            # Add neighbors to stack
            for neighbor in adj_map.get(current_cell, set()):
                if neighbor in candidate_cells and neighbor not in visited_cells:
                    stack.append(neighbor)
        
        # Calculate island centroid
        island_centroid = np.full(3, np.nan)
        if current_island_volume > 1e-15:
            island_centroid = current_island_moment / current_island_volume
        
        islands.append({
            'id': island_id_counter,
            'volume': current_island_volume,
            'centroid': island_centroid,
            'cell_count': len(current_island_cells),
            'global_cell_indices': current_island_cells
        })
    
    logging.info(f"Found {len(islands)} islands with total volume {total_island_volume:.6e}")
    return islands, total_island_volume, total_candidate_volume