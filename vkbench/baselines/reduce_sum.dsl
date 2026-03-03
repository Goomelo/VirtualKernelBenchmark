smov acc, 0.0
for i in 0:n:8
vload vx, x, i, 8
vreduce_sum tmp, vx, 8
sadd acc, acc, tmp
endfor
sstore out, 0, acc
