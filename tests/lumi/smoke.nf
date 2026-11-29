/*
Short validation using the actual PiNN MD and CP2K labelling/merge modules:
  nextflow -C "$LUMI_REPO/nextflow.config" run "$LUMI_REPO/tests/lumi/smoke.nf" \
    -profile lumi --model /absolute/path/model --geometry /absolute/path/initial.xyz \
    --cp2k_input /absolute/path/complete-single-point.inp \
    --lumi_gpu_queue dev-g --lumi_gpu_time 10min \
    --lumi_cpu_queue debug --lumi_cpu_time 10min -with-trace
This runs 20 MD steps and one single-point label. The complete CP2K input
must describe the supplied geometry; this test does not insert XYZ coordinates.
Omit --model or --cp2k_input to test one branch.

For MACE, use the run example in conf/lumi.config with params.md_ps = 0.01,
params.md_log_steps = 1, and --lumi_gpu_queue dev-g --lumi_gpu_time 10min.
For training, reuse tests/atomic_dress/smoke.nf with a small labelled dataset
and a target global step one greater than the input checkpoint. Name the
input labels.{yml,tfr}: train and eval are reserved output basenames.
Respect dev-g's per-user limits; production defaults remain small-g/small.

Validation reused existing ROCm environments and H3O+ inputs: 20-step MACE
and PiNN MD, one PiNN training update, one converged CP2K label, TIPS input
generation/merge, and the extraction/cache-resume regression all passed.
Compute tests used dev-g/debug; production small-g/small allocation directives
were checked separately. These are compatibility tests, not multi-day MD
stability or scientific convergence tests.
*/

nextflow.enable.dsl = 2
params.model = null
params.geometry = null
params.cp2k_input = null
params.publish = 'smoke-output'
include { md } from '../../nextflow/module/pinn.nf'
include { labelAttempt } from '../../nextflow/module/cp2k-label.nf'
include { merge } from '../../nextflow/module/tips.nf'
workflow {
    if (params.model) {
        md(Channel.of(tuple('pinn-md', file(params.model, checkIfExists:true),
            file(params.geometry, checkIfExists:true), '--ensemble nvt --dt 0.5 --t 0.01 --T 330 --log-every 1')))
    }
    if (params.cp2k_input) {
        labelAttempt(Channel.of(tuple('cp2k', file(params.cp2k_input, checkIfExists:true),
            file(params.geometry, checkIfExists:true), 1,
            file("${params.lumi_repo}/bin/cp2k_label.py", checkIfExists:true))))
        merge(labelAttempt.out.map { name, result ->
            assert new groovy.json.JsonSlurper().parseText(result.resolve('label-outcome.json').text).valid
            tuple(name, [0], [result.resolve('cp2k.log')], '-f cp2klog')
        })
    }
}
