### UIC Class 2025 Fall, ECE432 PROJECT
### By Jasper Wen
###

import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Linear algebra {0, 1} utilities
# -------------------------
def generate_inv(M):
    ## Invert a square binary matrix M over GF(2).
    M = M.copy() % 2
    n = M.shape[0]
    aug = np.concatenate([M, np.eye(n, dtype=np.uint8)], axis=1)
    for i in range(n):
        # find pivot
        if aug[i, i] == 0:
            pivot = np.where(aug[i:, i] == 1)[0]
            if pivot.size == 0:
                print("    Matrix not invertible in GF(2).")
                return M, False
            pivot = pivot[0] + i
            aug[[i, pivot]] = aug[[pivot, i]]
        # eliminate other rows
        for j in range(n):
            if j != i and aug[j, i] == 1:
                aug[j, :] ^= aug[i, :]
    return aug[:, n:] % 2, True

def Generate_H(m, n, col_weight, max_tries):
    ## Generate random full-rank parity-check matrix.
    for i in range(max_tries):
        H = np.zeros((m, n), dtype=np.uint8)
        for col in range(n):
            rows = np.random.choice(m, size=col_weight, replace=False)
            H[rows, col] = 1
        if np.linalg.matrix_rank(H % 2) == m:
            ##print(f"Generate full-rank H after {i+1} tries.")
            return H % 2
    raise RuntimeError("Failed to generate full-rank H.")

# -------------------------
# Encoder
# -------------------------
def Generate_G(H, k, m):
    """
    Partition H = [A | B], where B is m×m and invertible.
    Then G = [I_k | P], with P = A^T * (B^{-T}) mod 2.
    """
    A = H[:, :k]
    B = H[:, k:]
    if np.linalg.matrix_rank(B % 2) < m:
        print("    Right submatrix B is not invertible. Try regenerating H.")
        return H, False
    B_inv, mode = generate_inv(B)
    if not mode:
        return H, False
    P = (A.T @ (B_inv.T)) % 2
    G = np.concatenate([np.eye(k, dtype=np.uint8), P], axis=1) % 2
    assert np.all((H @ G.T) % 2 == 0), "H * G^T != 0"
    return G, True

def encode_systematic(msg, G):
    """codeword = [msg | parity], G is systematic."""
    msg = np.array(msg, dtype=np.uint8)
    cw = (msg @ G) % 2
    return cw.astype(np.uint8)

# -------------------------
# Channel / decoder
# -------------------------
def chn_sigma(snr_db, rate):
    snr_lin = 10**(snr_db / 10)
    sigma = np.sqrt(1 / (2 * rate * snr_lin))
    return sigma

def chn_awgn(x, sigma):
    X_bpsk = 1.0 - 2.0 * x    # map {0,1} → {+1,−1}
    y = X_bpsk + sigma * np.random.randn(*X_bpsk.shape)
    return y

def awgn(x, snr_db, rate):
    X_bpsk = 1.0 - 2.0 * x    # map {0,1} → {+1,−1}
    snr_lin = 10**(snr_db / 10)
    sigma = np.sqrt(1 / (2 * rate * snr_lin))
    y = X_bpsk + sigma * np.random.randn(*X_bpsk.shape)
    return y, sigma

def build_tanner(H):
    chk_to_vars = [[] for _ in range(H.shape[0])]
    var_to_chks = [[] for _ in range(H.shape[1])]
    for i, j in zip(*np.where(H == 1)):
        chk_to_vars[i].append(j)
        var_to_chks[j].append(i)
    return chk_to_vars, var_to_chks
# =============================================
# LDPC Min-Sum Decoder
# =============================================
def ldpc_min_sum_decode(llr, H, chk_to_vars, var_to_chks, max_iter=50):
    m_, n_ = H.shape
    v2c = {(v, c): llr[v] for v in range(n_) for c in var_to_chks[v]}
    c2v = {(c, v): 0.0 for v in range(n_) for c in var_to_chks[v]}
    for it in range(max_iter):
        # check node update
        for c in range(m_):
            vs = chk_to_vars[c]
            for v in vs:
                msgs = [v2c[(vv, c)] for vv in vs if vv != v]
                sgn = np.prod(np.sign(msgs))
                val = np.min(np.abs(msgs)) if msgs else 0.0
                c2v[(c, v)] = sgn * val
        # variable update
        hard = np.zeros(n_, dtype=np.uint8)
        for v in range(n_):
            total = llr[v] + sum(c2v[(c, v)] for c in var_to_chks[v])
            for c in var_to_chks[v]:
                v2c[(v, c)] = total - c2v[(c, v)]
            hard[v] = 0 if total >= 0 else 1
        if np.all((H @ hard) % 2 == 0):
            return hard, True, it + 1
    return hard, False, max_iter

# =============================================
# Slepian–Wolf (Distributed Lossless) Min-Sum Decoder (syndrome-based)
# =============================================

def slepian_min_sum_decode(llr, H, s, chk_to_vars, var_to_chks, max_iter=50):
    m_, n_ = H.shape
    v2c = {(v, c): llr[v] for v in range(n_) for c in var_to_chks[v]}
    c2v = {(c, v): 0.0 for v in range(n_) for c in var_to_chks[v]}

    for it in range(max_iter):
        # Check node update
        for c in range(m_):
            vs = chk_to_vars[c]
            for v in vs:
                msgs = [v2c[(vv, c)] for vv in vs if vv != v]
                sgn = np.prod(np.sign(msgs)) if msgs else 1.0
                val = np.min(np.abs(msgs)) if msgs else 0.0
                # Syndrome correction: flip sign if s[c]=1
                #print(type(s[c]))
                if isinstance(s[c], np.intc):
                    c2v[(c, v)] = sgn * val * ((-1) ** s[c])
                    #c2v[(c, v)] = sgn * val * (np.power(-1, s[c]))
                else:
                    print("Syndrome:", s[c])
                    return np.zeros(n_, dtype=np.uint8), False, max_iter

        # Variable node update
        hard = np.zeros(n_, dtype=np.uint8)
        for v in range(n_):
            total = llr[v] + sum(c2v[(c, v)] for c in var_to_chks[v])
            for c in var_to_chks[v]:
                v2c[(v, c)] = total - c2v[(c, v)]
            hard[v] = 0 if total >= 0 else 1

        if np.all((H @ hard) % 2 == s):
            return hard, True, it + 1

    return hard, False, max_iter
# =====================================================
# Simulate AWGN LDPC Error Rate
# =====================================================
def Simulate_LDPC_Error_Rate(n, k, m, sampe_data, G_Matrix, H_Matrix, snr_db):
    rate = k / n
    sigma_chn = chn_sigma(snr_db, rate)
    chk_to_vars, var_to_chks = build_tanner(H_Matrix)
    mat_cnt = 0
    mismat_cnt = 0
    i = 0
    for orig_msg in sampe_data:
        i += 1
        s_msg = encode_systematic(orig_msg, G_Matrix)
        ## generate received message through AWGN
        y = chn_awgn(s_msg, sigma_chn)
        llr = 2 * y / (sigma_chn ** 2)
        decoded, success, iters = ldpc_min_sum_decode(llr, H_Matrix, chk_to_vars, var_to_chks, 50)
        decoded_msg = decoded[:k]
        match_mode = np.array_equal(orig_msg, decoded_msg)
        if match_mode:
            mat_cnt += 1
        else:
            mismat_cnt += 1
        #print("Match? ", np.array_equal(orig_msg, decoded_msg))
        if i % 200 == 0:  ## report progress every 200 tests
            print(f"Sample [{i}], Decoding success={success}, iters={iters} ...")
            if match_mode:
                print("    Match witH Syndrome:", (H_Matrix @ decoded) % 2)
            else:
                print("    Mismatch with Syndrome:", (H_Matrix @ decoded) % 2)
    return mat_cnt, mismat_cnt

# =====================================================
# Simulate slepian wolf by SNR
# =====================================================
def Simulate_slepian_by_snr(data_bits, pc_bits, col_weight, snr_start, snr_stop, snr_step, simul_size):
    print("\nStart simulation using different SNR values ...")
    error_epoch = []
    snr_epoch = []
    k = data_bits
    m = pc_bits
    n = k + m
    rate = k / n
    ## generate sample data
    X_Data = []  # message vector
    for _ in range(simul_size):
        xi = np.random.randint(0, 2, n)
        X_Data.append(xi)
    ## parity check matrix H
    H = Generate_H(m, n, col_weight, 100)
    ## tanner graphy
    chk_to_vars, var_to_chks = build_tanner(H)
    epoch = 0
    for snr in np.arange(snr_start, snr_stop, snr_step):
        print(f"  SNR:{snr:.1f}")
        snr_val = snr
        mat_cnt = 0
        mismat_cnt = 0
        for i in range(simul_size):
            yi, sigma = awgn(X_Data[i], snr_val, rate)
            s = (H @ X_Data[i]) % 2
            ## Decode
            llr = 2 * yi / (sigma ** 2)
            x_decompress, success, iters = slepian_min_sum_decode(llr, H, s, chk_to_vars, var_to_chks, 50)
            if success:
                mat_cnt += 1
            else:
                mismat_cnt += 1
            if i % 300 == 0:  ## report progress every 300 tests
                print(f"      Sample [{i}], Decoding success={success}, iters={iters} ...")
        slepian_err_rate = mismat_cnt / msg_cnt
        error_epoch.append(slepian_err_rate)
        snr_epoch.append(snr)
        epoch += 1
        print(f"    Match count: {mat_cnt}, Mismatch count: {mismat_cnt}, Error rate:{slepian_err_rate * 100:.2f}%\n")
        if slepian_err_rate == 0:
            break
    print(f"Slepian-Wolf (Distributed Lossless) by SNR - Data Size:{n}, Compress Size:{m}")
    print(error_epoch)
    print(snr_epoch)
    return error_epoch, snr_epoch
# =====================================================
# Simulate slepian wolf by compress (code) rate
# =====================================================
def Simulate_slepian_by_parity(data_bits, snr_val, col_weight, parity_start, parity_stop, parity_step, sim_Vec, simul_size):
    print("\nStart simulation using different SNR values ...")
    k_s = data_bits
    error_epoch = []
    parity_epoch = []
    snr_s = snr_val
    epoch_s = 0
    for j in range(parity_start, parity_stop, parity_step):
        epoch_s += 1
        m_s = j
        n_s = k_s + m_s
        rate_s = k_s / n_s
        print(f"  Epoch({epoch_s}) Data size:{n_s}, Compress Size:{m_s} ...")
        ## generate parity check matrix H
        H_S = Generate_H(m_s, n_s, col_weight,100)
        #print("H shape:", H_S.shape)
        ## tanner graphy
        chk_to_vars_s, var_to_chks_s = build_tanner(H_S)
        ## generate simulation data
        X_S = []       # message vector
        Y_S = []       # correlated message vector
        Sigma_S = []   # correlated Sigma vector
        if len(sim_Vec) == simul_size:
            for dt_s in sim_Vec:
                ## dt_s is a k bits vector
                #m_tail = np.random.randint(0, 2, m_s)
                #xi_s = np.concatenate((dt_s, m_tail))
                xi_s = dt_s[:n_s]   ## get the first n_s element
                yi_s, sigma_s = awgn(xi_s, snr_s, rate_s)
                X_S.append(xi_s)
                Y_S.append(yi_s)
                Sigma_S.append(sigma_s)
        else:
            for _ in range(simul_size):
                xi_s = np.random.randint(0, 2, n_s)
                yi_s, sigma_s = awgn(xi_s, snr_s, rate_s)
                X_S.append(xi_s)
                Y_S.append(yi_s)
                Sigma_S.append(sigma_s)
        ## Start Slepian–Wolf simulation
        mat_cnt_s = 0
        mismat_cnt_s = 0
        for i in range(simul_size):
            ## calculate Syndrome as compressed data
            sym = (H_S @ X_S[i]) % 2
            ## Decode
            llr_s = 2 * Y_S[i] / (Sigma_S[i] ** 2)
            x_decompress, success, iters = slepian_min_sum_decode(llr_s, H_S, sym, chk_to_vars_s, var_to_chks_s, 50)
            #bit_err = np.mean(x_decompress != X_Data[i])
            if success:
                mat_cnt_s += 1
            else:
                mismat_cnt_s += 1
            if i % 300 == 0:  ## report progress every 300 tests
                print(f"      Sample [{i}], Decoding success={success}, iters={iters} ...")
        slepian_err_rate = mismat_cnt_s / simul_size
        error_epoch.append(slepian_err_rate)
        parity_epoch.append(j)
        print(f"    Match count: {mat_cnt_s}, Mismatch count: {mismat_cnt_s}, Error rate:{slepian_err_rate * 100:.2f}%\n")
        if slepian_err_rate == 0:
            break
    return error_epoch, parity_epoch
# =====================================================
# Main
# =====================================================
if __name__ == "__main__":
    np.random.seed(9740)
    # Parameters
    k = 64
    ## code rate : m/n,
    km_ratio = 2  ## k:m ~= 2:1
    m = k // km_ratio
    n = k + m
    rate = k / n
    col_weight = 3  # ones per column in H (sparsity)
    MAX_H_TRIES = 1000
    msg_cnt = 5000
    MAX_EPOCH = 1000
    # AWGN channel Parameters
    snr_db = 4.0  ## higher snr, lower noize
    #
    H = []
    G = []
    print("Generate LDPC H & G ...")
    for genTry in range(MAX_H_TRIES):
        print(f"[ {genTry + 1}] tries to generate H & G")
        H = Generate_H(m, n, col_weight, 100)
        G, mode = Generate_G(H, k, m)
        if mode:
            break
    print("H shape:", H.shape)
    #print(H)
    print("G shape:", G.shape)
    #print(G)
    ## generate AWGN sigma
    sigma_chn = chn_sigma(snr_db, rate)
    chk_to_vars, var_to_chks = build_tanner(H)
    Orig_Data = []
    for _ in range(msg_cnt):
        smp_data = np.random.randint(0, 2, k)
        Orig_Data.append(smp_data)
    mat_cnt = 0
    mismat_cnt = 0
    mat_cnt, mismat_cnt = Simulate_LDPC_Error_Rate(n, k, m, Orig_Data, G, H, snr_db)
    ldpc_err_rate = mismat_cnt/msg_cnt
    print("LDPC Parameters:")
    print(f"      Data:{k} bits, Parity:{m} bits, Msg: {n} bits, Code Rate: {m/n:.2f}")
    print(f"      AWGN SNR:{snr_db}")
    print(f"      Testing Sample:{msg_cnt}\n")
    print(f"Match count: {mat_cnt}, Mismatch count: {mismat_cnt}, Error rate:{ldpc_err_rate * 100:.2f}%\n")
    ## Slepian–Wolf (Distributed Lossless)
    ## generate simulation data
    X_Data = []   # message vector
    Y_Data = []   # correlated message vector
    ## generate AWGN sigma
    sigma_chn = chn_sigma(snr_db, rate)
    for _ in range(msg_cnt):
        xi = np.random.randint(0, 2, n)
        yi = chn_awgn(xi, sigma_chn)
        X_Data.append(xi)
        Y_Data.append(yi)
    ## Start Slepian–Wolf simulation
    mat_cnt = 0
    mismat_cnt = 0
    for i in range(msg_cnt):
        ## calculate Syndrome as compressed data
        s = (H @ X_Data[i]) % 2
        ## Decode
        llr = 2 * Y_Data[i] / (sigma_chn ** 2)
        x_decompress, success, iters = slepian_min_sum_decode(llr, H, s, chk_to_vars, var_to_chks, 50)
        bit_err = np.mean(x_decompress != X_Data[i])
        if success:
            mat_cnt += 1
        else:
            mismat_cnt += 1
        if i % 300 == 0:  ## report progress every 200 tests
            print(f"Sample [{i}], Decoding success={success}, iters={iters} ...")
            if success:
                print("    Match witH Syndrome:", (H @ x_decompress) % 2)
            else:
                print("    Mismatch with Syndrome:", (H @ x_decompress) % 2)
    slepian_err_rate = mismat_cnt / msg_cnt
    print(f"\nSlepian-Wolf - n:{n} bits, m:{m} bits, Compress Rate(n/m): {n/m:.4f}")
    print(f"    AWGN SNR:{snr_db}")
    print(f"    Testing Sample:{msg_cnt}\n")
    print(f"Match count: {mat_cnt}, Mismatch count: {mismat_cnt}, Error rate:{slepian_err_rate * 100:.2f}%\n")
    ######
    x_test1 = np.random.randint(0, 2, n)
    y_test1 = chn_awgn(x_test1, sigma_chn)
    print(x_test1)
    print(y_test1)
    ### X  -> Y
    s_X = (H @ x_test1) % 2
    print(s_X)
    llr_Y = 2 * y_test1 / (sigma_chn ** 2)
    print(llr_Y)
    x_decode, success_test1, iters_test1 = slepian_min_sum_decode(llr_Y, H, s_X, chk_to_vars, var_to_chks, 50)
    if success_test1:
        print(x_test1)
        print(x_decode)
    else:
        print("Fail to decode X")
    ####
    s_Y = (H @ y_test1) % 2
    print(s_Y)
    llr_X = 2 * x_test1 / (sigma_chn ** 2)
    y_decode, success_test2, iters_test2 = slepian_min_sum_decode(llr_X, H, s_Y, chk_to_vars, var_to_chks, 50)
    if success_test2:
        print(y_test1)
        print(y_decode)
    else:
        print("Fail to decode Y")



    #####
    ## Simulate 1: Simulate Slepian-Wolf by SNR
    m_parity = k   # km_ratio = 1, k:m ~= 1:1
    #######
    #error_snr = []
    #snr_list = []
    error_snr, snr_list = Simulate_slepian_by_snr(k, m_parity, col_weight,2.0, 6.0, 0.2, msg_cnt)

    ## Simulate 2: Simulate Slepian-Wolf by code rate
    print(f"\nSlepian-Wolf by compress rate (code rate), LDPC block size k: {k} bits ...")
    snr_m = 4.0  ## higher snr, lower noize
    #Orig_Data
    parity_start = (k // 2) - 10
    parity_stop = k + 10
    X_Data = []  # message vector
    #X_Data.append(0)
    n_max = k + parity_stop + 1
    for _ in range(msg_cnt):
        x_tmp = np.random.randint(0, 2, n_max)
        X_Data.append(x_tmp)
    #error_compress, m_list = Simulate_slepian_by_parity(k, snr_m, col_weight, parity_start, parity_stop, 1, Orig_Data, msg_cnt)
    error_compress, m_list = Simulate_slepian_by_parity(k, snr_m, col_weight, parity_start, parity_stop,1, X_Data, msg_cnt)
    ## plot trend line
    #fig, (fig1, fig2) = plt.subplots(1, 2, figsize=(10, 6))
    fig, (fig1, fig2) = plt.subplots(2,1, figsize=(10, 6))
    #plt.figure(figsize=(10, 6))
    # plot figure 1
    #fig1.plot(snr_epoch, error_epoch, c='blue', alpha=1)
    fig1.plot(snr_list, error_snr, c='blue', alpha=1)
    # plt.legend()
    fig1.set_xlabel('SNR')
    fig1.set_ylabel('Compress Error Rate')
    fig1.set_title(f'Slepian-Wolf, LDPC Block (k:{k} bits), Date Size:{n} bits, Compress Size:{m}, Sample Count: {msg_cnt} ')
    #plot figure 2
    fig2.plot(m_list, error_compress, c='blue', alpha=1)
    fig2.set_xlabel('Compress Bits: m')
    fig2.set_ylabel('Compress Error Rate')
    fig2.set_title(f'Slepian-Wolf Compress Using LDPC Block (k:{k} bits) & AWGN SNR {snr_db}, Sample Count: {msg_cnt} ')
    # plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    #


