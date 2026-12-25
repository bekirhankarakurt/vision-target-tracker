set(VTT_UNIT_TESTS spectral filters scale kalman control tracking utils selection fusion one_euro thermal dataset)

foreach(name IN LISTS VTT_UNIT_TESTS)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE vtt_core)
  vtt_set_project_options(test_${name})
  add_test(NAME unit.${name} COMMAND test_${name})
  set_tests_properties(unit.${name} PROPERTIES TIMEOUT 300)
endforeach()

target_compile_definitions(test_dataset PRIVATE "VTT_TEST_DIR=\"${CMAKE_CURRENT_BINARY_DIR}\"")

if(VTT_BUILD_APPS)
  set(SYNTH_VIDEO ${CMAKE_CURRENT_BINARY_DIR}/synthetic.avi)
  set(SYNTH_GT ${CMAKE_CURRENT_BINARY_DIR}/synthetic_gt.csv)

  add_test(NAME integration.generate
           COMMAND vtt_synth --out ${SYNTH_VIDEO} --gt ${SYNTH_GT})
  set_tests_properties(integration.generate PROPERTIES FIXTURES_SETUP synthetic_video)

  foreach(algo mosse kcf)
    add_test(NAME integration.headless_${algo}
             COMMAND vtt --input ${SYNTH_VIDEO} --gt ${SYNTH_GT} --algo ${algo} --headless
                     --csv ${CMAKE_CURRENT_BINARY_DIR}/track_${algo}.csv
                     --min-iou 0.65 --max-center-error 8)
    set_tests_properties(integration.headless_${algo} PROPERTIES
                         FIXTURES_REQUIRED synthetic_video TIMEOUT 300)
  endforeach()

  add_test(NAME integration.overlay_video
           COMMAND vtt --input ${SYNTH_VIDEO} --gt ${SYNTH_GT} --headless --max-frames 30
                   --output ${CMAKE_CURRENT_BINARY_DIR}/overlay.avi)
  set_tests_properties(integration.overlay_video PROPERTIES FIXTURES_REQUIRED synthetic_video)

  set(THERMAL_PGM ${CMAKE_CURRENT_BINARY_DIR}/thermal.pgm)
  set(THERMAL_GT ${CMAKE_CURRENT_BINARY_DIR}/thermal_gt.csv)
  add_test(NAME integration.generate_thermal
           COMMAND vtt_synth --thermal --frames 100 --out ${THERMAL_PGM} --gt ${THERMAL_GT})
  set_tests_properties(integration.generate_thermal PROPERTIES FIXTURES_SETUP thermal_sequence)
  add_test(NAME integration.thermal
           COMMAND vtt --thermal --input ${THERMAL_PGM} --gt ${THERMAL_GT} --headless
                   --min-iou 0.65 --max-center-error 8)
  set_tests_properties(integration.thermal PROPERTIES FIXTURES_REQUIRED thermal_sequence TIMEOUT 300)
  add_test(NAME cli.rejects_non_pgm_thermal
           COMMAND vtt --thermal --input ${THERMAL_GT} --headless --roi 1,1,10,10)
  set_tests_properties(cli.rejects_non_pgm_thermal PROPERTIES
                       FIXTURES_REQUIRED thermal_sequence
                       PASS_REGULAR_EXPRESSION "frame 0: not a binary PGM")

  add_test(NAME cli.help COMMAND vtt --help)
  add_test(NAME cli.version COMMAND vtt --version)
  add_test(NAME cli.rejects_bad_option COMMAND vtt --bogus)
  set_tests_properties(cli.rejects_bad_option PROPERTIES WILL_FAIL TRUE)
  add_test(NAME cli.rejects_missing_input COMMAND vtt --input does_not_exist.avi --headless --roi 1,1,10,10)
  set_tests_properties(cli.rejects_missing_input PROPERTIES WILL_FAIL TRUE)
  add_test(NAME cli.synth_help COMMAND vtt_synth --help)
  add_test(NAME cli.bench_help COMMAND vtt_bench --help)
  add_test(NAME cli.bench_version COMMAND vtt_bench --version)

  set(BENCH_SEQ ${CMAKE_CURRENT_BINARY_DIR}/otb_synth)
  add_test(NAME integration.generate_otb
           COMMAND vtt_synth --frames-dir ${BENCH_SEQ} --frames 80)
  set_tests_properties(integration.generate_otb PROPERTIES FIXTURES_SETUP otb_sequence)
  add_test(NAME integration.bench
           COMMAND vtt_bench --dataset ${BENCH_SEQ} --algo both
                   --csv ${CMAKE_CURRENT_BINARY_DIR}/bench.csv
                   --results ${CMAKE_CURRENT_BINARY_DIR}/bench_results
                   --min-auc 0.90 --min-precision 0.95)
  set_tests_properties(integration.bench PROPERTIES FIXTURES_REQUIRED otb_sequence TIMEOUT 300)

  set(EMPTY_DATASET ${CMAKE_CURRENT_BINARY_DIR}/empty_dataset)
  add_test(NAME integration.bench_empty_setup
           COMMAND ${CMAKE_COMMAND} -E make_directory ${EMPTY_DATASET})
  set_tests_properties(integration.bench_empty_setup PROPERTIES FIXTURES_SETUP empty_dataset)
  add_test(NAME integration.bench_empty
           COMMAND vtt_bench --dataset ${EMPTY_DATASET})
  set_tests_properties(integration.bench_empty PROPERTIES
                       FIXTURES_REQUIRED empty_dataset WILL_FAIL TRUE)
endif()

if(VTT_ENABLE_SANITIZERS)
  get_property(vtt_all_tests DIRECTORY PROPERTY TESTS)
  set_tests_properties(${vtt_all_tests} PROPERTIES
    ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp:print_suppressions=0")
endif()
