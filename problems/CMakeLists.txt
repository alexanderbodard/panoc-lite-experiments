include(GNUInstallDirs)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Uses Python to generate a CasADi problem and compile it as a loadable module
function(casadi_function_codegen_python name formulation horizon)
    set(problem_name "${name}_${formulation}_${horizon}")
    set(args "-m" "alpaqa_mpc_benchmarks.generate_problem"
             "${name}" "${formulation}" "${horizon}")
    add_custom_command(OUTPUT "${problem_name}.c"
                        COMMAND Python3::Interpreter
                        ARGS ${args}
                        BYPRODUCTS "${problem_name}.csv"
                        CODEGEN)
    add_library("${problem_name}" MODULE "${problem_name}.c")
    set_target_properties("${problem_name}" PROPERTIES PREFIX "" DEBUG_POSTFIX ""
                          OUTPUT_NAME ${problem_name})
    add_custom_command(TARGET "${problem_name}" POST_BUILD
                       COMMAND ${CMAKE_COMMAND}
                       ARGS -E copy "${problem_name}.csv"
                            "$<TARGET_FILE_DIR:${problem_name}>")
    install(TARGETS "${problem_name}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES "$<TARGET_FILE_DIR:${problem_name}>/${problem_name}.csv"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endfunction()

set(problems "quadcopter" "realistic_quadcopter" "hermans_bicycle" "hanging_chain")
foreach (problem ${problems})
    casadi_function_codegen_python(${problem} "ss" 32)
endforeach()
