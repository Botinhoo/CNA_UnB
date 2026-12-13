program bissecao_prog
implicit none
real*8 a, b, tol, raiz

! Etapa 6: entrada de dados
print *, 'Limite inferior: '
read *, a
print *, 'Limite superior: '
read *, b
print *, 'Tolerancia: '
read *, tol

! Etapa 6: validacao
if (a >= b) then
   print *, 'Erro: o limite inferior deve ser menor que o superior.'
else if (tol <= 0.0d0) then
   print *, 'Erro: a tolerancia deve ser positiva.'
else if (f(a) == 0.0d0) then
   print *, 'O limite inferior ja e raiz: ', a
else if (f(b) == 0.0d0) then
   print *, 'O limite superior ja e raiz: ', b
else if (f(a)*f(b) > 0.0d0) then
   print *, 'Erro: f(a) e f(b) tem o mesmo sinal.'
else
   raiz = bissecao(a, b, tol)
   print *, 'Raiz aproximada: ', raiz
end if

contains

! Etapa 5: funcao matematica
real*8 function f(x)
   real*8 x
   f = x*x - 2.0d0
   ! Etapa 8B: troque a linha acima por
   ! f = x**3 - x - 2.0d0
end function

! Etapas 5 e 7: metodo da bissecao
real*8 function bissecao(a0, b0, tol)
   real*8 a0, b0, tol
   real*8 a, b, m
   integer k
   a = a0
   b = b0
   k = 0
   do while ((b - a)/2.0d0 > tol .and. k < 100)
      k = k + 1
      m = (a + b)/2.0d0
      write(*,'(i3, 3f13.6)') k, a, b, m
      if (f(m) == 0.0d0) then
         bissecao = m
         return
      end if
      if (f(a)*f(m) < 0.0d0) then
         b = m
      else
         a = m
      end if
   end do
   m = (a + b)/2.0d0
   bissecao = m
end function

end program
