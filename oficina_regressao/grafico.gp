set terminal pngcairo size 900,600
set output 'grafico.png'
set xlabel 'Tempo (s)'
set ylabel 'Diferenca de temperatura (K)'
set grid
plot 'dados.dat' w p pt 7 title 'Dados', 'ajuste.dat' w l lw 2 title 'Ajuste'
set output
