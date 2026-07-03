"""
Kernel Computation: Convolution to Matrix
==========================================

This program demonstrates that a convolution operation can be performed
as a single matrix multiplication.

It works for generic dimensions:
    - Input feature map:  (C_in, H, W)
    - Filter bank:        (C_out, C_in, KH, KW)
    - Stride:              (sH, sW)
    - Padding:              (pH, pW)

Pipeline
--------
1. direct_convolution()   -> "ground truth" produced by sliding the filter
                              over the input in the usual way.
2. im2col()                -> unrolls every receptive field of the (padded)
                              input feature map into a column of a matrix.
3. kernel_to_matrix()       -> flattens every filter into a row of a matrix.
4. matrix multiplication    -> (kernel_matrix) @ (im2col_matrix) gives the
                              output feature map, reshaped back to
                              (C_out, H_out, W_out).
5. The two outputs (direct convolution vs matrix multiplication) are
   compared and the results (including intermediate matrices) are written
   to a separate output file: conv_to_matrix_output.txt
"""

import numpy as np


# ----------------------------------------------------------------------
# 1. Direct (naive) convolution -- ground truth
# ----------------------------------------------------------------------
def direct_convolution(input_fm, filters, stride=(1, 1), padding=(0, 0)):
    """
    Perform a standard 'sliding window' convolution (cross-correlation,
    as is standard in deep learning frameworks).

    Parameters
    ----------
    input_fm : ndarray, shape (C_in, H, W)
    filters  : ndarray, shape (C_out, C_in, KH, KW)
    stride   : tuple (sH, sW)
    padding  : tuple (pH, pW)

    Returns
    -------
    output : ndarray, shape (C_out, H_out, W_out)
    """
    C_in, H, W = input_fm.shape
    C_out, C_in_f, KH, KW = filters.shape
    assert C_in == C_in_f, "Filter in-channels must match input channels"

    sH, sW = stride
    pH, pW = padding

    padded = np.pad(
        input_fm, ((0, 0), (pH, pH), (pW, pW)), mode="constant", constant_values=0
    )
    H_pad, W_pad = padded.shape[1], padded.shape[2]

    H_out = (H_pad - KH) // sH + 1
    W_out = (W_pad - KW) // sW + 1

    output = np.zeros((C_out, H_out, W_out))

    for co in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                h_start, w_start = i * sH, j * sW
                receptive_field = padded[:, h_start:h_start + KH, w_start:w_start + KW]
                output[co, i, j] = np.sum(receptive_field * filters[co])

    return output


# ----------------------------------------------------------------------
# 2. im2col: transform the input feature map into a matrix
# ----------------------------------------------------------------------
def im2col(input_fm, kernel_size, stride=(1, 1), padding=(0, 0)):
    """
    Unroll every receptive field of the (padded) input into a column.

    Parameters
    ----------
    input_fm    : ndarray, shape (C_in, H, W)
    kernel_size : tuple (KH, KW)
    stride      : tuple (sH, sW)
    padding     : tuple (pH, pW)

    Returns
    -------
    col_matrix : ndarray, shape (C_in*KH*KW, H_out*W_out)
    (H_out, W_out) : output spatial dimensions
    """
    C_in, H, W = input_fm.shape
    KH, KW = kernel_size
    sH, sW = stride
    pH, pW = padding

    padded = np.pad(
        input_fm, ((0, 0), (pH, pH), (pW, pW)), mode="constant", constant_values=0
    )
    H_pad, W_pad = padded.shape[1], padded.shape[2]

    H_out = (H_pad - KH) // sH + 1
    W_out = (W_pad - KW) // sW + 1

    col_matrix = np.zeros((C_in * KH * KW, H_out * W_out))

    col_idx = 0
    for i in range(H_out):
        for j in range(W_out):
            h_start, w_start = i * sH, j * sW
            patch = padded[:, h_start:h_start + KH, w_start:w_start + KW]
            col_matrix[:, col_idx] = patch.reshape(-1)  # C_in*KH*KW flattened
            col_idx += 1

    return col_matrix, (H_out, W_out)


# ----------------------------------------------------------------------
# 3. Flatten the filter bank into a matrix
# ----------------------------------------------------------------------
def kernel_to_matrix(filters):
    """
    Flatten every filter (C_in, KH, KW) into a single row.

    Parameters
    ----------
    filters : ndarray, shape (C_out, C_in, KH, KW)

    Returns
    -------
    kernel_matrix : ndarray, shape (C_out, C_in*KH*KW)
    """
    C_out = filters.shape[0]
    return filters.reshape(C_out, -1)


# ----------------------------------------------------------------------
# 4. Matrix-multiplication based convolution
# ----------------------------------------------------------------------
def matrix_convolution(input_fm, filters, stride=(1, 1), padding=(0, 0)):
    """
    Perform convolution as: output = kernel_matrix @ im2col_matrix

    Returns
    -------
    output        : ndarray, shape (C_out, H_out, W_out)
    kernel_matrix : ndarray, shape (C_out, C_in*KH*KW)
    col_matrix    : ndarray, shape (C_in*KH*KW, H_out*W_out)
    """
    C_out, C_in, KH, KW = filters.shape

    col_matrix, (H_out, W_out) = im2col(
        input_fm, (KH, KW), stride=stride, padding=padding
    )
    kernel_matrix = kernel_to_matrix(filters)

    out_matrix = kernel_matrix @ col_matrix          # (C_out, H_out*W_out)
    output = out_matrix.reshape(C_out, H_out, W_out)

    return output, kernel_matrix, col_matrix


# ----------------------------------------------------------------------
# 5. Helper: pretty-printer for arrays (used when writing to file)
# ----------------------------------------------------------------------
def array_to_str(name, arr):
    return f"{name}  shape={arr.shape}\n{np.array2string(arr, precision=3, suppress_small=True)}\n"


# ----------------------------------------------------------------------
# Demo / self-test
# ----------------------------------------------------------------------
def run_demo(input_fm, filters, stride, padding, case_name, out_lines):
    direct_out = direct_convolution(input_fm, filters, stride=stride, padding=padding)
    matrix_out, kernel_matrix, col_matrix = matrix_convolution(
        input_fm, filters, stride=stride, padding=padding
    )

    match = np.allclose(direct_out, matrix_out, atol=1e-8)

    out_lines.append("=" * 70)
    out_lines.append(f"CASE: {case_name}")
    out_lines.append("=" * 70)
    out_lines.append(f"Input shape : {input_fm.shape}   (C_in, H, W)")
    out_lines.append(f"Filter shape: {filters.shape}   (C_out, C_in, KH, KW)")
    out_lines.append(f"Stride: {stride}   Padding: {padding}")
    out_lines.append("")
    out_lines.append(array_to_str("Input feature map", input_fm))
    out_lines.append(array_to_str("Filters", filters))
    out_lines.append(array_to_str("im2col matrix (unrolled input)", col_matrix))
    out_lines.append(array_to_str("Kernel matrix (unrolled filters)", kernel_matrix))
    out_lines.append(array_to_str("Output via DIRECT convolution", direct_out))
    out_lines.append(array_to_str("Output via MATRIX multiplication", matrix_out))
    out_lines.append(f"Outputs match (np.allclose): {match}")
    out_lines.append("")

    print(f"[{case_name}] direct-vs-matrix convolution match: {match}")
    return match


def main():
    out_lines = []
    all_match = True

    # ---- Case 1: single channel, small, no padding, stride 1 ----
    np.random.seed(0)
    input1 = np.random.randint(0, 10, size=(1, 5, 5)).astype(float)
    filters1 = np.random.randint(-2, 3, size=(1, 1, 3, 3)).astype(float)
    all_match &= run_demo(input1, filters1, (1, 1), (0, 0), "1 channel, 5x5 input, 3x3 filter, stride1, no pad", out_lines)

    # ---- Case 2: multi-channel input, multiple filters (out channels) ----
    input2 = np.random.randint(0, 5, size=(3, 6, 6)).astype(float)   # 3 input channels
    filters2 = np.random.randint(-1, 2, size=(4, 3, 3, 3)).astype(float)  # 4 output filters
    all_match &= run_demo(input2, filters2, (1, 1), (0, 0), "3 channels, 6x6 input, 4 filters of 3x3, stride1, no pad", out_lines)

    # ---- Case 3: with stride and padding ----
    input3 = np.random.randint(0, 5, size=(2, 7, 7)).astype(float)
    filters3 = np.random.randint(-2, 3, size=(3, 2, 3, 3)).astype(float)
    all_match &= run_demo(input3, filters3, (2, 2), (1, 1), "2 channels, 7x7 input, 3 filters of 3x3, stride2, pad1", out_lines)

    # ---- Case 4: rectangular (non-square) kernel and input ----
    input4 = np.random.randint(0, 5, size=(2, 8, 5)).astype(float)
    filters4 = np.random.randint(-2, 3, size=(2, 2, 4, 2)).astype(float)
    all_match &= run_demo(input4, filters4, (1, 1), (0, 0), "2 channels, 8x5 input, 2 filters of 4x2 (rectangular), stride1, no pad", out_lines)

    summary = f"\nALL CASES MATCH: {all_match}\n"
    out_lines.append("=" * 70)
    out_lines.append(summary)
    print(summary)

    # ---- write everything to a separate output file ----
    output_path = "conv_to_matrix_output.txt"
    with open(output_path, "w") as f:
        f.write("\n".join(out_lines))

    print(f"Full results written to: {output_path}")


if __name__ == "__main__":
    main()
