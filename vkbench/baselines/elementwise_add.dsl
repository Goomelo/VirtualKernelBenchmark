for i in 0:n:8
vload vx, x, i, 8
vload vy, y_in, i, 8
vadd vz, vx, vy, 8
vstore y, i, vz, 8
endfor
