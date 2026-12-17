set datafile missing "nan"
set terminal pngcairo size 1200,800 enhanced font "Arial,12"

# ---------- 2D heatmap ----------
set output "epsilon_diff_heatmap.png"
set view map
set size ratio -1
set xrange [-0.5:31.5]
set yrange [-0.5:19.5]
set xtics 0,2,31
set ytics 0,2,19
set xlabel "x"
set ylabel "y"
set title "epsilon_real - epsilon  (белый = 0)"
set palette defined (-0.5 "blue", 0 "white", 0.5 "red")
set cbrange [-0.5:0.5]
set colorbox vertical user origin 0.90,0.15 size 0.03,0.70
unset key
plot "combined_grid.txt" using 1:2:($3-$6) with image notitle

# ---------- 3D поверхность ----------
set output "epsilon_diff_3d.png"
set view 60,30
set pm3d at b
set palette defined (-0.5 "blue", 0 "white", 0.5 "red")
set cbrange [-0.5:0.5]
set xlabel "x"
set ylabel "y"
set zlabel "epsilon_real - epsilon"
set title "Разность epsilon_real - epsilon"
splot "combined_grid.txt" using 1:2:($3-$6) with pm3d notitle
