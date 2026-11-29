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
