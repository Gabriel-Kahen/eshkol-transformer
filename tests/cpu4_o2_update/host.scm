;;; The host substitutes the Scheme roster; actual native O2 seals each pair.
(use-modules ((rnrs arithmetic bitwise) #:select (bitwise-and)))
(load-helper-forms "native/o2_wave2_extension.esk"
  '(o2-native-last-error-category o2-native-builder-create o2-native-builder-set
    o2-native-builder-finish o2-native-optimizer-completed-updates
    o2-native-optimizer-schedule-factor-bits o2-native-optimizer-require-absent-gradients
    o2-i64-max o2-optimizers o2-fail-raw o2-fail o2-native-fail-raw o2-native-fail
    o2-exact-nonnegative-i64? o2-member-identity? o2-find-identity o2-hex-digit
    o2-binary32-bits o2-finite-nonnegative? o2-positive-finite? o2-require-optimizer))
(extern ptr host-canonical-identity ptr i64 :real et_g3c4_private_training_lease_identity_v1)
(extern ptr host-canonical-parameter ptr i64 :real et_g3c4_private_training_lease_parameter_v1)
(load (string-append project "/native/tr3_o2_step_clear_extension.esk"))
;; Model an arena promotion at the exact publication boundary. The rooted
;; row and its token have fresh identities, while the prepublication local
;; still points to the original row.
(define primitive-vector-set! vector-set!)
(define ticket-promotions 0)
(define (vector-set! destination index value)
  (if (and value (= index 0) (defined? 'cpu4-o2-active-update)
           (eq? destination cpu4-o2-active-update))
      (let ((copy (vector-copy value)))
        (set! ticket-promotions (+ ticket-promotions 1))
        (primitive-vector-set! copy 0 (vector-copy (vector-ref value 0)))
        (primitive-vector-set! destination index copy))
      (primitive-vector-set! destination index value)))
(load (string-append project "/native/cpu4_o2_update_extension.esk"))

(define host-handles (make-vector 14 #f))
(define host-binding-record (make-vector 12 #f))
(vector-set! host-binding-record 5 caller-lease)
(vector-set! host-binding-record 10 host-handles)
(set! cpu4-model-binding-check-internal
  (lambda (token)
    (cpu4-model-binding-native-lease-internal token)
    host-binding-record))

(define (option bits) (o2-binary32-bits 'host-o2-fixture bits))
(define builder (o2-native-builder-create 14 0 0 1 2 5 (option "3e800000")))
(caller-check "real O2 builder" (not (null? builder)))
(define optimizer-handles
  (let loop ((index 0))
    (if (= index 14) '()
        (let ((handle (host-canonical-identity caller-lease index))
              (parameter (host-canonical-parameter caller-lease index)))
          (vector-set! host-handles index handle)
          (caller-check "real O2 enrolment of canonical C4 handle"
            (= (o2-native-builder-set builder index parameter handle
                 (option "3c23d70a") (option "3f666666") (option "3f7fbe77")
                 (option "322bcc77") (option "3dcccccd")) 0))
          (cons handle (loop (+ index 1)))))))
(define native-optimizer (o2-native-builder-finish builder))
(caller-check "real O2 finish" (not (null? native-optimizer)))
(define optimizer (vector 'host-optimizer))
(define optimizer-record (vector optimizer native-optimizer #f #f #f optimizer-handles))
(set! o2-optimizers (list optimizer-record))

(define (update-host-guard-and-roster!)
  (let ((caught
         (guile-guard (error (#t error))
           (set! deny-next-guard #t)
           (cpu4-o2-update-prepare-internal! caller-binding optimizer observation 0)
           #f)))
    (caller-check "handler denial precedes pending ticket and WRITE"
      (and (eq? caught guard-denied) (not (vector-ref cpu4-o2-active-update 0)))))
  (masked-check-idle)
  ;; These Scheme roster doubles are rejected before native WRITE or O2.
  (vector-set! optimizer-record 5 (cdr optimizer-handles))
  (caller-reject-at "truncated O2 roster rejected" 'invalid-argument 'cpu4-o2-update-prepare!
    #f 0 (lambda () (cpu4-o2-update-prepare-internal! caller-binding optimizer observation 0)))
  (vector-set! optimizer-record 5 optimizer-handles)
  (set! o2-optimizers
    (list optimizer-record (vector (vector 'other-optimizer) #f #f #f #f
                                   (list (car optimizer-handles)))))
  (caller-reject-at "overlapping O2 registry row rejected" 'invalid-state 'cpu4-o2-update-prepare!
    #f 0 (lambda () (cpu4-o2-update-prepare-internal! caller-binding optimizer observation 0)))
  (set! o2-optimizers (list optimizer-record))
  (masked-check-idle))

(define (update-host-commit-denial!)
  (let* ((ticket (cpu4-o2-update-prepare-internal! caller-binding optimizer observation 0))
         (binding-check cpu4-model-binding-check-internal)
         (denial (vector 'host-commit-binding-denial))
         (caught
           (guard (failure (#t failure))
             (set! cpu4-model-binding-check-internal (lambda (candidate) (raise denial)))
             (cpu4-o2-update-commit-internal! ticket)
             #f)))
    (set! cpu4-model-binding-check-internal binding-check)
    (caller-check "precommit failure preserves exact condition and pending ticket"
      (and (eq? caught denial)
           (eq? ticket (vector-ref (vector-ref cpu4-o2-active-update 0) 0))
           (not (= (cpu4-t4-native-enter caller-lease 1) 0))))
    (caller-check "exact ticket still aborts after prewrite rejection"
      (cpu4-o2-update-abort-internal! ticket))
    (masked-check-idle)
    (caller-check-snapshot original (caller-snapshot 0 1))
    (caller-check-snapshot gradients (caller-snapshot 1 1))))
