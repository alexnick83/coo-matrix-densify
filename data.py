import argparse
import matplotlib.pyplot as plt

try:
        import cupy as xp
        from cupyx.scipy import sparse
        # Check if cupy is actually working. This could still raise
        # a cudaErrorInsufficientDriver error or something.
        xp.abs(1)

except Exception as e:
    import numpy as xp
    from scipy import sparse


def generate_primitive_unit_cell(size: int,
                                 dtype: xp.dtype = xp.complex128,
                                 rng: xp.random.Generator = None) -> xp.ndarray:
    """Generate a primitive unit cell of given size and dtype.

    Parameters
    ----------
    size: int
        Size of the primitive unit cell (size x size).
    dtype: xp.dtype, optional
        Data type of the primitive unit cell elements (default is xp.complex128).
    rng: xp.random.Generator, optional
        Random number generator to use. If None, the default generator is used (default is None).
    Returns
    -------
    xp.ndarray: The generated unit cell.
    """

    rng = rng or xp.random.default_rng()
    unit_cell = rng.standard_normal(size=(size, size))
    if xp.iscomplexobj(dtype):
        unit_cell = unit_cell + 1j * rng.standard_normal(size=(size, size))
    unit_cell = unit_cell.astype(dtype)
    return unit_cell


def generate_transport_cell(primitive_unit_cell: xp.ndarray,
                            num_unit_cells: int = 1,
                            cell_type: str = 'main', # 'main', 'upper', 'lower'
                            density: float = 1.0,
                            format: str = 'csr') -> sparse.spmatrix:
    """Generate a transport cell by stacking primitive unit cells.

    Parameters
    ----------
    primitive_unit_cell: xp.ndarray
        The primitive unit cell to be stacked.
    num_unit_cells: int, optional
        Number of times to stack the primitive unit cell (default is 1).
    cell_type: str, optional
        Type of the cell ('main', 'upper', 'lower') (default is 'main').
    density: float, optional
        Density of the transport cell (default is 1.0).
    format: str, optional
        Sparse matrix format (default is 'csr').
    Returns
    -------
    sparse.spmatrix: The generated transport cell.
    """

    assert num_unit_cells >= 1, "num_unit_cells must be at least 1"
    assert cell_type in ['main', 'upper', 'lower'], "cell_type must be 'main', 'upper', or 'lower'"
    assert 0 < density <= 1.0, "density must be in (0, 1]"
    assert format in ['csr', 'csc', 'coo'], "format must be 'csr', 'csc', or 'coo'"

    size = primitive_unit_cell.shape[0] * num_unit_cells
    transport_cell = xp.zeros((size, size), dtype=primitive_unit_cell.dtype)

    for i in range(num_unit_cells):
        row_start = i * primitive_unit_cell.shape[0]
        row_end = row_start + primitive_unit_cell.shape[0]

        cell_columns = range(num_unit_cells)  # 'main' cell
        if cell_type == 'upper':
            cell_columns = range(0, i + 1)
        elif cell_type == 'lower':
            cell_columns = range(i, num_unit_cells)

        for j in cell_columns:
            col_start = j * primitive_unit_cell.shape[1]
            col_end = col_start + primitive_unit_cell.shape[1]
            transport_cell[row_start:row_end, col_start:col_end] = primitive_unit_cell
    
    # Apply sparsity
    # NOTE: Sparsity pattern is applied on the full transport cell for simplicity.
    if density < 1.0:
        mask = xp.random.default_rng().uniform(size=transport_cell.shape) < density
        print(f"Mask nnz: {xp.sum(mask)} / {mask.size} ({100 * xp.sum(mask) / mask.size:.2f}%)")
        transport_cell = transport_cell * mask
    
    # Sparsify the matrix
    transport_cell = sparse.csr_matrix(transport_cell)
    if format == 'csc':
        transport_cell = transport_cell.tocsc()
    elif format == 'coo':
        transport_cell = transport_cell.tocoo()
    
    # Canonicalize the sparse matrix
    transport_cell.sum_duplicates()
    transport_cell.eliminate_zeros()
    transport_cell.sort_indices()
    assert transport_cell.has_sorted_indices

    print(f"Transport cell nnz: {transport_cell.nnz} / {transport_cell.shape[0] * transport_cell.shape[1]} "
          f"({100 * transport_cell.nnz / (transport_cell.shape[0] * transport_cell.shape[1]):.2f}%)")
    return transport_cell


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate transport cell matrices.")
    parser.add_argument('--size', type=int, default=512, help='Size of the primitive unit cell.')
    parser.add_argument('--num_cells', type=int, default=4, help='Number of unit cells to stack.')
    parser.add_argument('--cell_type', type=str, default='main', choices=['main', 'upper', 'lower'], help='Type of transport cell.')
    parser.add_argument('--density', type=float, default=0.5, help='Density of the transport cell.')
    parser.add_argument('--format', type=str, default='csr', choices=['csr', 'csc', 'coo'], help='Sparse matrix format.')
    args = parser.parse_args()

    primitive_cell = generate_primitive_unit_cell(args.size)
    transport_cell = generate_transport_cell(primitive_cell,
                                             num_unit_cells=args.num_cells,
                                             cell_type=args.cell_type,
                                             density=args.density,
                                             format=args.format)
    
    if transport_cell.__format__ != 'coo':
        transport_cell = transport_cell.tocoo()
    
    rows, cols = transport_cell.row, transport_cell.col
    if xp.__name__ != 'numpy':
        rows = xp.asnumpy(rows)
        cols = xp.asnumpy(cols)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(cols, rows, s=1)
    plt.title(f'Transport Cell Sparsity Pattern\nType: {args.cell_type}, Density: {args.density}, Size: {transport_cell.shape}')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.xlim(0, transport_cell.shape[1])
    plt.ylim(0, transport_cell.shape[0])
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.savefig('transport_cell_sparsity.png', dpi=300)
    plt.show()
