;;; Guile supplies Scheme identity adapters. D2 owns the native batch and borrow.
(use-modules ((srfi srfi-34) #:select (guard) #:prefix guile-))
(define deny-next-guard #f)
(define guard-denied (vector 'host-handler-installation-denied))
(define-syntax guard
  (syntax-rules ()
    ((_ clauses body ...)
     (begin
       (if deny-next-guard
           (begin (set! deny-next-guard #f) (raise guard-denied)))
       (guile-guard clauses body ...)))))
(load-helper-forms "internal/d2/lib/d2_semantic_core.esk"
  '(d2-core-load-unsigned-le))
(load-helper-file (list-ref (command-line) 3)
  '(d2-fail-raw d2-fail d2-native-fail-raw d2-native-fail d2-native-last-status
    d2-native-borrow-begin d2-native-borrow-end d2-native-borrow-inputs
    d2-native-borrow-targets d2-native-borrow-loss-mask d2-borrow-view d2-borrow-end!
    d2-token-batch-inputs d2-token-batch-targets d2-token-batch-loss-mask
    d2-token-tensor-with-view-internal))
(extern i64 host-dataset-open ptr i64 :real et_d2_dataset_open_v1)
(extern i64 host-dataset-close ptr :real et_d2_dataset_close_v1)
(extern i64 host-batch-create ptr i64 i64 i64 :real et_d2_batch_create_v1)
(extern i64 host-batch-write ptr i64 i64 ptr i64 ptr i64 i64
        :real et_d2_batch_write_pair_i64le_span_v1)
(extern i64 host-batch-seal ptr i64 :real et_d2_batch_seal_v1)
(extern i64 host-batch-release ptr i64 :real et_d2_batch_release_v1)

(define dataset-storage (make-bytevector 1 0))
(define dataset (bytevector->pointer dataset-storage))
(caller-check "host D2 dataset open" (= (host-dataset-open dataset 0) 0))
(define generation (host-batch-create dataset 1 4 68))
(caller-check "host D2 batch created" (> generation 0))
(define input-words (make-bytevector 16 0))
(define target-words (make-bytevector 16 0))
(bytevector-u8-set! input-words 0 3)
(bytevector-u8-set! input-words 8 3)
(bytevector-u8-set! target-words 0 3)
(bytevector-u8-set! target-words 8 41)
(caller-check "host D2 native input and target data"
  (= (host-batch-write dataset generation 0 input-words 16 target-words 16 2) 0))
(caller-check "host D2 native seal" (= (host-batch-seal dataset generation) 0))

(define batch (vector 'batch))
(define inputs (vector 'inputs))
(define targets (vector 'targets))
(define mask (vector 'loss-mask))
(define batch-capability
  (vector #f dataset generation #f 'batch inputs targets mask))
(define core
  (vector 'd2-dataset-state #f
    "sha256:eshkol-byte-tokenizer-v1:aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704"
    256 1 4))
(define state (make-vector 16 0))
(vector-set! state 1 dataset)
(vector-set! state 6 core)
(define (d2-dataset-state owner operation)
  (if (eq? owner dataset) state (d2-fail 'invalid-argument operation "foreign host dataset")))
(define (d2-core-state-valid? candidate tag)
  (and (eq? candidate core) (eq? tag (vector-ref core 0))))
(define (d2-current-capability value kind operation)
  (if (and (eq? value batch) (eq? kind 'batch))
      batch-capability
      (d2-fail 'invalid-argument operation "foreign host batch")))
(define (d2-current-tensor-capability value operation)
  (cond ((eq? value inputs) (vector #f dataset generation #f 'inputs))
        ((eq? value targets) (vector #f dataset generation #f 'targets))
        ((eq? value mask) (vector #f dataset generation #f 'loss-mask))
        (else (d2-fail 'invalid-argument operation "foreign host view"))))

(load (string-append project "/native/cpu4_masked_microbatch_extension.esk"))
(define with-update? (> (length (command-line)) 4))
(if with-update? (load (string-append project "/tests/cpu4_o2_update/host.scm")))
(load (string-append project "/tests/cpu4_masked_caller/masked_cases.esk"))
(define denied
  (guile-guard (caught (#t caught))
    (set! deny-next-guard #t)
    (d2-token-tensor-with-view-internal inputs (lambda (view) #f))
    #f))
(caller-check "handler-installation denial precedes native D2 borrow"
  (and (eq? denied guard-denied) (= (masked-live-borrows) 0)
       (= (vector-ref state 15) 0)))
(masked-check-plane inputs 32 0 expected-input)
(if with-update?
    (begin
      (update-host-guard-and-roster!)
      (update-host-commit-denial!)
      (load (string-append project "/tests/cpu4_o2_update/update_cases.esk"))
      (caller-check "WRITE publication promotion exercised across failure, abort, and commit"
        (>= ticket-promotions 6))))
(caller-check "host caller still owns batch release" (= (host-batch-release dataset generation) 0))
(caller-check "host caller still owns dataset close" (= (host-dataset-close dataset) 0))
(caller-check "canonical lease prepare-release" (= (fixture-prepare-release caller-lease) 0))
(caller-check "canonical lease commit-release" (= (fixture-commit-release caller-lease) 0))
(caller-report "OBS-DETACHED" 0 observation)
(display (if with-update? "CPU4 O2 UPDATE PASS HOST checks=" "CPU4 MASKED CALLER PASS HOST checks=")) (display caller-checks) (newline)
