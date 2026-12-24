// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! No workflow of the router runs a step beside one that other steps wait for.
//!
//! wfaas before 1.1.0 can miss a step that ends just after one running beside it. It then
//! fails the run as deadlocked, and the steps waiting for the missed one never run.

use std::collections::{HashMap, HashSet};

use mesh::{
    config::RouterConfig,
    core::steps::{
        create_local_worker_workflow, create_tokenizer_registration_workflow,
        create_worker_removal_workflow, create_worker_update_workflow,
    },
};
use wfaas::{StepId, WorkflowData, WorkflowDefinition};

fn assert_waited_steps_run_alone<D: WorkflowData>(workflow: WorkflowDefinition<D>) {
    // Every step's ancestors; a step is defined after those it waits for.
    let mut before: HashMap<&StepId, HashSet<&StepId>> = HashMap::new();
    for step in &workflow.steps {
        let mut ancestors = HashSet::new();
        for dep in step.depends_on.iter().chain(&step.depends_on_any) {
            ancestors.extend(&before[dep]);
            ancestors.insert(dep);
        }
        before.insert(&step.id, ancestors);
    }
    for waited in before.values().flatten() {
        for (step, ancestors) in &before {
            assert!(
                step == waited || ancestors.contains(waited) || before[waited].contains(step),
                "{}: {step} can run beside {waited}, which other steps wait for",
                workflow.id
            );
        }
    }
}

#[test]
fn no_workflow_runs_a_step_beside_one_others_wait_for() {
    assert_waited_steps_run_alone(create_local_worker_workflow(&RouterConfig::default()));
    assert_waited_steps_run_alone(create_worker_removal_workflow());
    assert_waited_steps_run_alone(create_worker_update_workflow());
    assert_waited_steps_run_alone(create_tokenizer_registration_workflow());
}
