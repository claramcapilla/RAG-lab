"""Plan jerárquico para dividir fichas técnicas de medicamentos.

Agrupa la información por secciones clínicas y administrativas. Las hojas del
árbol señalan las rutas JSON que se incorporan a cada grupo de chunks.
"""

from chunking.utilities import SplitNode

DOCUMENT_PLAN_FC = SplitNode(
    name="complete_document",
    children=[
        # Identidad del medicamento y composición declarada
        SplitNode(
            name="medicine_identification_and_indications",
            children=[
                SplitNode(
                    name="medicine_name_pharmaceutical_form",
                    children=[
                        SplitNode(
                            name="medicine_name",
                            fields=["medicine_name"]
                        ),
                        SplitNode(
                            name="pharmaceutical_form",
                            fields=["pharmaceutical_form"]
                        )
                    ]
                ),
                # Uso clínico: indicaciones, pauta y situaciones en que no debe usarse.
                SplitNode(
                    name="indications",
                    fields=["indications"]
                )
            ]
        ),

        SplitNode(
            name="posology",
            fields=["posology"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="contraindications",
            fields=["contraindications"],
            split_dict_entries=True,
        ),

        # Precauciones y efectos relevantes para el tratamiento y la seguridad.
        SplitNode(
            name="warnings_and_precautions",
            fields=["warnings_and_precautions"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="interactions",
            fields=["interactions"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="pregnancy_and_lactation",
            fields=["pregnancy_and_lactation"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="effects_on_driving",
            fields=["effects_on_driving"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="adverse_reactions",
            fields=["adverse_reactions"],
            split_dict_entries=True,
        ),

        # Información farmacológica del medicamento.
        SplitNode(
            name="overdose",
            fields=["overdose"],
            split_dict_entries=True,
        ),

        SplitNode(
            name="pharmacodynamics",
            fields=["pharmacodynamics"],
            split_dict_entries=True,
        ),

        
        SplitNode(
            name="pharmacokinetics",
            fields=["pharmacokinetics"],
            split_dict_entries=True,
        ),

        # Propiedades farmacéuticas, conservación y manipulación.
        SplitNode(
            name="pharmaceutical_properties_and_handling",
            children=[
                SplitNode(
                    name="excipients",
                    fields=["excipients"]
                ),
                SplitNode(
                    name="incompatibilities_shelf_life",
                    children=[
                        SplitNode(
                            name="incompatibilities",
                            fields=["incompatibilities"]
                        ),
                        SplitNode(
                            name="shelf_life",
                            fields=["shelf_life"]
                        )
                    ]
                ),
                SplitNode(
                    name="storage_packaging_and_handling",
                    children=[
                        SplitNode(
                            name="storage_container",
                            children=[
                                SplitNode(
                                    name="storage_conditions",
                                    fields=["storage_conditions"]
                                ),
                                SplitNode(
                                    name="container",
                                    fields=["container"]
                                )
                            ]
                        ),
                        SplitNode(
                            name="handling_instructions",
                            fields=["handling_instructions"]
                        )
                    ]
                )
            ]
        ),

        # Versión del esquema utilizado y fuente
        SplitNode(
            name="schema_version_and_source",
            children=[
                SplitNode(
                    name="schema_version",
                    fields=["schema_version"]
                ),
                SplitNode(
                    name="_source",
                    fields=["_source"]
                )
            ]
        ),

        # Titular y número de autorización de comercialización.
        SplitNode(
            name="marketing_authorisation_information",
            children=[
                SplitNode(
                    name="marketing_authorisation_holder",
                    fields=["marketing_authorisation_holder"]
                ),
                SplitNode(
                    name="marketing_authorisation_number",
                    fields=["marketing_authorisation_number"]
                )
            ]
        ),

        # Mantiene juntos composición, principio activo, concentración y vía de administración
        # para que la información esencial de administración conserve su contexto.
        SplitNode(
            name="composition_active_ingredient_strength_and_administration",
            children=[
                SplitNode(
                    name="active_ingredient_strength",
                    children=[
                        SplitNode(
                            name="composition_active_ingredient",
                            children=[
                                SplitNode(
                                    name="composition",
                                    fields=["composition"]
                                ),
                                SplitNode(
                                    name="active_ingredient",
                                    fields=["active_ingredient"]
                                )
                            ]
                        ),
                        SplitNode(
                            name="strength",
                            fields=["strength"]
                        )
                    ]
                ),
                SplitNode(
                    name="route_of_administration",
                    fields=["route_of_administration"]
                )
            ]
        ),

        # Datos de financiación, presentaciones y códigos nacionales consultados.
        SplitNode(
            name="reimbursement_presentations_and_national_codes",
            children=[
                SplitNode(
                    name="reimbursement_and_presentation_details",
                          children=[
                              SplitNode(
                                  name="presentation_status_source_and_count",
                                  children=[
                                      SplitNode(
                                          name="status_queried_by",
                                          children=[
                                              SplitNode(
                                                  name="status",
                                                  fields=["reimbursement.status"]
                                              ),
                                              SplitNode(
                                                  name="queried_by",
                                                  fields=["reimbursement.queried_by"]
                                              )
                                          ]
                                      ),
                                      SplitNode(
                                          name="source_n",
                                          children=[
                                              SplitNode(
                                                  name="source",
                                                  fields=["reimbursement.source"]
                                              ),
                                              SplitNode(
                                                  name="n_presentations",
                                                  fields=["reimbursement.n_presentations"]
                                              )
                                          ]
                                      )
                                  ]
                              ),
                              SplitNode(
                                  name="presentations",
                                  fields=["reimbursement.presentations"]
                              )
                          ]
                          ),
                SplitNode(
                    name="national_codes",
                    fields=["national_codes"]
                )
            ]
        )
    ]
)