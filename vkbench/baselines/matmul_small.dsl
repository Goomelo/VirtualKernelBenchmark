for i in 0:m:1
for j in 0:n:1
smov acc, 0.0
for kk in 0:k:1
smul a_idx, i, k
sadd a_idx, a_idx, kk
sload a_val, A, a_idx
smul b_idx, kk, n
sadd b_idx, b_idx, j
sload b_val, B, b_idx
smul prod, a_val, b_val
sadd acc, acc, prod
endfor
smul c_idx, i, n
sadd c_idx, c_idx, j
sstore C, c_idx, acc
endfor
endfor
