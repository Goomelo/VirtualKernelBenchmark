smov sq_sum, 0.0
for i in 0:n:8
vload vx, x, i, 8
vmul vsq, vx, vx, 8
vreduce_sum tmp, vsq, 8
sadd sq_sum, sq_sum, tmp
endfor
sdiv mean_sq, sq_sum, n
sadd denom_raw, mean_sq, eps
ssqrt denom, denom_raw
sdiv scale, 1.0, denom
for i in 0:n:8
vload vx, x, i, 8
vload vw, weight, i, 8
vscale vnorm, vx, scale, 8
vmul vy, vnorm, vw, 8
vstore y, i, vy, 8
endfor
