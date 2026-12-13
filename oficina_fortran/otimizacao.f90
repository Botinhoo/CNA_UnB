program otimizacao
implicit none
real*8 x1, x2, x3, f1, f2, f3
real*8 num, den, xnovo, fnovo
integer k, maxit
real*8 tol, erro, xanterior

! Etapa 3: tres pontos iniciais
x1 = 0.0
x2 = 1.0
x3 = 2.0
f1 = x1**4 - 3.0*x1 + 2.0
f2 = x2**4 - 3.0*x2 + 2.0
f3 = x3**4 - 3.0*x3 + 2.0
print *, x1, f1
print *, x2, f2
print *, x3, f3

! Etapa 6: laco
tol = 1.0e-6
maxit = 50
k = 0
erro = 1.0
xanterior = x2
print *, 'iteracao, xnovo, f(xnovo), erro'
do while (erro > tol .and. k < maxit)
   k = k + 1

   ! Etapa 4: vertice da parabola
   num = f1*(x2**2-x3**2) + &
         f2*(x3**2-x1**2) + &
         f3*(x1**2-x2**2)
   den = 2.0*(f1*(x2-x3) + &
              f2*(x3-x1) + &
              f3*(x1-x2))
   if (abs(den) < 1.0e-12) then
      print *, 'Interpolacao degenerada.'
      exit
   end if
   xnovo = num/den
   fnovo = xnovo**4 - 3.0*xnovo + 2.0

   ! Etapa 7: protecoes
   if (xnovo <= x1 .or. xnovo >= x3) then
      print *, 'Vertice fora do intervalo.'
      exit
   end if
   if (xnovo == x2) then
      print *, 'Sem progresso numerico.'
      exit
   end if

   ! Etapa 6: erro e log
   erro = abs(xnovo-xanterior)/max(1.0d0,abs(xnovo))
   print *, k, xnovo, fnovo, erro
   xanterior = xnovo

   ! Etapa 5: atualizar o trio
   if (xnovo < x2) then
      if (fnovo < f2) then
         x3 = x2
         f3 = f2
         x2 = xnovo
         f2 = fnovo
      else
         x1 = xnovo
         f1 = fnovo
      end if
   else
      if (fnovo < f2) then
         x1 = x2
         f1 = f2
         x2 = xnovo
         f2 = fnovo
      else
         x3 = xnovo
         f3 = fnovo
      end if
   end if
end do

! Resumo final
print *, 'Melhor ponto x2 = ', x2
print *, 'f(x2) = ', f2
print *, 'Iteracoes = ', k
print *, 'Erro final = ', erro
if (k == maxit .and. erro > tol) then
   print *, 'Limite de iteracoes atingido.'
end if

end program
