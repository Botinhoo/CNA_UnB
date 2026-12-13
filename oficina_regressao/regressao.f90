program regressao
implicit none
integer, parameter :: n = 11
integer i
real*8 x(n), y(n)
real*8 z(n)
real*8 sx, sz, sxx, sxz, a, b, c
real*8 xp, yp, dx

! Etapa 3: ler os dados
open(10, file='dados.dat', status='old')
do i = 1, n
   read(10,*) x(i), y(i)
   print *, i, x(i), y(i)
end do
close(10)

! Etapa 4: linearizar (z = ln y)
do i = 1, n
   z(i) = log(y(i))
   print *, x(i), z(i)
end do

! Etapa 5: somatorios
sx = 0.0d0
sz = 0.0d0
sxx = 0.0d0
sxz = 0.0d0
do i = 1, n
   sx = sx + x(i)
   sz = sz + z(i)
   sxx = sxx + x(i)**2
   sxz = sxz + x(i)*z(i)
end do
print *, sx, sz, sxx, sxz

! Etapa 5: coeficientes
b = (n*sxz - sx*sz)/(n*sxx - sx**2)
c = (sz - b*sx)/n
a = exp(c)
print *, 'a = ', a
print *, 'b = ', b

! Etapa 6: curva ajustada
dx = (x(n) - x(1))/100.0d0
open(20, file='ajuste.dat', status='replace')
do i = 0, 100
   xp = x(1) + i*dx
   yp = a*exp(b*xp)
   write(20,*) xp, yp
end do
close(20)
print *, 'Arquivo ajuste.dat criado.'

end program
