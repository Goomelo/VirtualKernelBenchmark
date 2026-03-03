for i in 0:n:8
vload vx, x, i, 8
vrelu vy, vx, 8
vstore y, i, vy, 8
endfor
