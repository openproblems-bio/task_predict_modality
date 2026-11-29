include { checkItemAllowed; paramsetsFromVariants; expandParamsets; methodMatchesParamset; checkMethodAllowed } from "${meta.resources_dir}/helper.nf"

workflow auto {
  findStates(params, meta.config)
    | meta.workflow.run(
      auto: [publish: "state"]
    )
}

// construct list of methods
methods = [
  mean_per_gene,
  random_predict,
  zeros,
  solution,
  knnr_py,
  knnr_r,
  cellmapper_linear,
  cellmapper_scvi,
  lm,
  guanlab_dengkw_pm,
  novel,
  simple_mlp,
  babel,
  senkin_tmp,
  scbutterfly,
  ss_opm,
  scipenn,
  observer_algebra
]

// construct list of metrics
metrics = [
  correlation,
  mse
]

workflow run_wf {
  take:
  input_ch

  main:

  /****************************
   * EXTRACT DATASET METADATA *
   ****************************/
  dataset_ch = input_ch

    // store original id for later use
    | map{ id, state ->
      [id, state + ["_meta": [join_id: id]]]
    }

    // extract the dataset metadata
    | extract_uns_metadata.run(
      key: "metadata_mod1",
      fromState: [input: "input_train_mod1"],
      toState: { id, output, state ->
        state + [
          dataset_uns_mod1: readYaml(output.output).uns
        ]
      }
    )

    | extract_uns_metadata.run(
      key: "metadata_mod2",
      fromState: [input: "input_test_mod2"],
      toState: { id, output, state ->
        state + [
          dataset_uns_mod2: readYaml(output.output).uns
        ]
      }
    )

    | map{ id, state ->
      def rna_norm = state.dataset_uns_mod1.modality == "GEX" ? state.dataset_uns_mod1.normalization_id : state.dataset_uns_mod2.normalization_id
      [id, state + [rna_norm: rna_norm]]
    }

  /***************************
   * RUN METHODS AND METRICS *
   ***************************/
  score_ch = dataset_ch

    // expand the channel so parameterised methods run once per paramset.
    // the paramsets are read from the --paramsets file if provided, and
    // default to the method components' info.variants.
    | flatMap { id, state ->
      def method_paramsets = state.paramsets
        ? readYaml(state.paramsets)
        : paramsetsFromVariants(methods)
      expandParamsets(id, state, method_paramsets)
    }

    // run all methods
    | runEach(
      components: methods,

      // use the 'filter' argument to only run a method on the normalisation the
      // component is asking for, to match paramset-tagged states to their method,
      // and to filter by --methods_include/--methods_exclude
      filter: { id, state, comp ->
        def norm = state.rna_norm
        def pref = comp.config.info.preferred_normalization
        // if the preferred normalisation is none at all,
        // we can pass whichever dataset we want
        def norm_check = (norm == "log_cp10k" && pref == "counts") || norm == pref
        def paramset_check = methodMatchesParamset(state, comp.config.name)
        def method_check = checkMethodAllowed(
          comp.config.name,
          state.paramset_name,
          state.methods_include,
          state.methods_exclude
        )

        norm_check && paramset_check && method_check
      },

      // define a new 'id' by appending the method name and paramset name to the dataset id
      id: { id, state, comp ->
        id + "." + comp.config.name + (state.paramset_name ? "." + state.paramset_name : "")
      },

      // use 'fromState' to fetch the arguments the component requires from the overall state,
      // along with the paramset arguments (if any)
      fromState: { id, state, comp ->
        def new_args = [
          input_train_mod1: state.input_train_mod1,
          input_train_mod2: state.input_train_mod2,
          input_test_mod1: state.input_test_mod1,
          seed: state.seed
        ]
        if (comp.config.info.type == "control_method") {
          new_args.input_test_mod2 = state.input_test_mod2
        }
        new_args + (state.paramset ?: [:])
      },

      // use 'toState' to publish that component's outputs to the overall state
      toState: { id, output, state, comp ->
        state + [
          method_id: comp.config.name,
          method_output: output.output
        ]
      }
    )

    // run all metrics
    | runEach(
      components: metrics,

      // use the 'filter' argument to only run the metrics the user asked for
      filter: { id, state, comp ->
        checkItemAllowed(
          comp.config.name,
          state.metrics_include,
          state.metrics_exclude,
          "metrics_include",
          "metrics_exclude"
        )
      },

      id: { id, state, comp ->
        id + "." + comp.config.name
      },
      // use 'fromState' to fetch the arguments the component requires from the overall state
      fromState: [
        input_test_mod2: "input_test_mod2", 
        input_prediction: "method_output"
      ],
      // use 'toState' to publish that component's outputs to the overall state
      toState: { id, output, state, comp ->
        state + [
          metric_id: comp.config.name,
          metric_output: output.output
        ]
      }
    )
    // extract the scores, tagged with the paramset used for the method
    // (null for control methods and methods without paramsets)
    | extract_uns_metadata.run(
      key: "extract_scores",
      fromState: [input: "metric_output"],
      toState: { id, output, state ->
        def uns = readYaml(output.output).uns
        uns.paramset_name = state.paramset_name
        uns.paramset = state.paramset
        state + [
          score_uns: uns
        ]
      }
    )

    | joinStates { ids, states ->
      // store the scores in a file
      def score_uns = states.collect{it.score_uns}
      def score_uns_yaml_blob = toYamlBlob(score_uns)
      def score_uns_file = tempFile("score_uns.yaml")
      score_uns_file.write(score_uns_yaml_blob)
      
      ["output", [output_scores: score_uns_file]]
    }

  /******************************
   * GENERATE OUTPUT YAML FILES *
   ******************************/
  // TODO: can we store everything below in a separate helper function?

  // extract the dataset metadata
  meta_ch = dataset_ch
    | joinStates { ids, states ->
      // store the dataset metadata in a file, one entry per dataset rather than
      // one per normalization
      def seen_dataset_ids = [] as Set
      def dataset_uns = states
        .findAll{state -> seen_dataset_ids.add(state.dataset_uns_mod2.dataset_id) }
        .collect{state ->
          def uns = state.dataset_uns_mod2.clone()
          uns.remove("normalization_id")
          uns
        }
      def dataset_uns_yaml_blob = toYamlBlob(dataset_uns)
      def dataset_uns_file = tempFile("dataset_uns.yaml")
      dataset_uns_file.write(dataset_uns_yaml_blob)

      // store the method configs in a file
      def method_configs = methods.collect{it.config}
      def method_configs_yaml_blob = toYamlBlob(method_configs)
      def method_configs_file = tempFile("method_configs.yaml")
      method_configs_file.write(method_configs_yaml_blob)

      // store the metric configs in a file
      def metric_configs = metrics.collect{it.config}
      def metric_configs_yaml_blob = toYamlBlob(metric_configs)
      def metric_configs_file = tempFile("metric_configs.yaml")
      metric_configs_file.write(metric_configs_yaml_blob)

      // store the task info in a file
      def task_info = readYaml(meta.resources_dir.resolve("_viash.yaml"))
      // commitId is null when nextflow runs from a local checkout instead of a revision
      if (workflow.commitId) {
        task_info.commit = workflow.commitId
      }
      // the launch time -- workflow.complete is only known once the run is over
      task_info.timestamp = workflow.start.toInstant()
        .truncatedTo(java.time.temporal.ChronoUnit.SECONDS).toString()
      def task_info_file = tempFile("task_info.yaml")
      task_info_file.write(toYamlBlob(task_info))

      // create output
      def new_state = [
        output_method_configs: method_configs_file,
        output_metric_configs: metric_configs_file,
        output_task_info: task_info_file,
        output_dataset_info: dataset_uns_file,
        _meta: states[0]._meta
      ]
      
      ["output", new_state]
    }

  // merge all of the output data 
  output_ch = score_ch
    | mix(meta_ch)
    | joinStates{ ids, states ->
      def mergedStates = states.inject([:]) { acc, m -> acc + m }
      [ids[0], mergedStates]
    }

  emit:
  output_ch
}
