"""Plan jerárquico para dividir guías y recomendaciones clínicas.

Organiza metadatos, alcance, contenido clínico y material complementario.
La jerarquía agrupa campos relacionados y separa secciones conceptualmente
distintas.
"""

from chunking.utilities import SplitNode

DOCUMENT_PLAN_GL = SplitNode(
    name="clinical_guideline_information",
    children=[
        # Identificación, procedencia, versión y público destinatario de la guía.
        SplitNode(
            name="guideline_metadata_and_summary",
            children=[
                SplitNode(
                    # Identificación formal y versionado del documento.
                    name="document_identity_and_publication",
                    children=[
                        SplitNode(
                            name="schema_title_and_authorship",
                            children=[
                                SplitNode(
                                    name="schema_document",
                                    children=[
                                        SplitNode(
                                            name="schema_version",
                                            fields=["metadata.schema_version"]
                                        ),
                                        SplitNode(
                                            name="document_type",
                                            fields=["metadata.document_type"]
                                        )
                                    ]
                                ),
                                # El título, la organización y los autores se agrupan para
                                # identificar conjuntamente quién publica la guía.
                                SplitNode(
                                    name="guideline_title_organisation_and_authors",
                                    children=[
                                        SplitNode(
                                            name="title_org",
                                            children=[
                                                SplitNode(
                                                    name="title",
                                                    fields=["metadata.title"]
                                                ),
                                                SplitNode(
                                                    name="organization",
                                                    fields=["metadata.organization"]
                                                )
                                            ]
                                        ),
                                        SplitNode(
                                            name="authors",
                                            fields=["metadata.authors"]
                                        )
                                    ]
                                )
                            ]
                        ),
                        SplitNode(
                            name="publication_and_extraction_details",
                            children=[
                                SplitNode(
                                    name="info_publication",
                                    children=[
                                        # Datos de publicación, versión y extracción de la fuente.
                                        SplitNode(
                                            name="year_version_language",
                                            children=[
                                                SplitNode(
                                                    name="year_version",
                                                    children=[
                                                        SplitNode(
                                                            name="year",
                                                            fields=["metadata.year"]
                                                        ),
                                                        SplitNode(
                                                            name="version",
                                                            fields=["metadata.version"]
                                                        )
                                                    ]
                                                ),
                                                SplitNode(
                                                    name="language",
                                                    fields=["metadata.language"]
                                                )
                                            ]
                                        ),
                                        SplitNode(
                                            name="source_extraction",
                                            children=[
                                                SplitNode(
                                                    name="source_pages",
                                                    fields=["metadata.source_pages"]
                                                ),
                                                SplitNode(
                                                    name="extraction_date",
                                                    fields=["metadata.extraction_date"]
                                                )
                                            ]
                                        )
                                    ]
                                )
                            ]
                        )
                    ]
                ),
                # Se mantiene separado de la síntesis: son indicadores de calidad, no
                # contenido narrativo de la guía.
                SplitNode(
                    name="quality_flags",
                    fields=["metadata.quality_flags"]
                ),
                # Audiencia y especialidad describen a quién se dirige; la
                # jurisdicción identifica el ámbito geográfico de aplicación.
                SplitNode(
                    name="intended_audience_specialty_and_jurisdiction",
                    children=[
                        SplitNode(
                            name="audience_specialty",
                            children=[
                                SplitNode(
                                    name="audience",
                                    fields=["metadata.audience"]
                                ),
                                SplitNode(
                                    name="specialty",
                                    fields=["metadata.specialty"]
                                )
                            ]
                        ),
                        SplitNode(
                            name="jurisdiction",
                            fields=["metadata.jurisdiction"]
                        )
                    ]
                ),
                # Síntesis general del contenido y las recomendaciones de la guía.
                SplitNode(
                    name="summary",
                    fields=["metadata.summary"]
                )
            ]
        ),
        # Relaciona las condiciones abordadas con sus áreas terapéuticas.
        SplitNode(
            name="clinical_scope_and_target_population",
            children=[
                SplitNode(
                    name="conditions_areas",
                    children=[
                        SplitNode(
                            name="conditions_covered",
                            fields=["scope.conditions_covered"]
                        ),
                        SplitNode(
                            name="therapeutic_areas",
                            fields=["scope.therapeutic_areas"]
                        )
                    ]
                ),
                # Agrupa la población destinataria con los entornos donde se atiende.
                SplitNode(
                    name="settings_population",
                    children=[
                        SplitNode(
                            name="care_settings",
                            fields=["scope.care_settings"]
                        ),
                        SplitNode(
                            name="target_population",
                            fields=["scope.target_population"]
                        )
                    ]
                )
            ]
        ),
        # Índice jerárquico del documento.
        SplitNode(
            name="toc",
            fields=["toc"] # Se conserva cada elemento del índice completo.
        ),
        # # Contenido clínico y recursos organizados por tema.
        SplitNode(
            name="condition_specific_guidance",
            fields=["conditions"] # Se conserva cada condición como una unidad completa.
        ),
        SplitNode(
            name="treatment_pathways",
            fields=["treatment_pathways"] # Cada itinerario se mantiene completo.
        ),
        SplitNode(
            name="document_sections",
            fields=["document_sections"] # Cada sección se mantiene completa
        ),
        SplitNode(
            name="therapies_index",
            fields=["therapies_index"] # Cada entrada del índice se mantiene completa.
        ),
        # Medidas de seguridad y manejo de toxicidades e infecciones.
        SplitNode(
            name="treatment_safety_and_risk_management",
            children=[
                # Agrupa los distintos tipos de medidas de seguridad de la guía.
                SplitNode(
                    name="toxicities",
                    fields=["safety.toxicities"]
                ),
                SplitNode(
                    name="prophylaxis",
                    fields=["safety.prophylaxis"]
                ),
                SplitNode(
                    name="infection_management",
                    fields=["safety.infection_management"]
                )
            ]
        ),
        # Recomendaciones clínicas y materiales de apoyo relacionados.
        SplitNode(
            name="clinical_recommendations",
            fields=["recommendations"] # Cada recomendación se conserva como una unidad.
        ),
        SplitNode(
            name="supporting_clinical_resources",
            fields=["artifacts"] # Se mantienen completos los recursos asociados.
        ),
        SplitNode(
            name="special_populations",
            fields=["special_populations"] # Cada población especial se conserva completa.
        ),
        SplitNode(
            name="glossary",
            fields=["glossary"] # Cada término mantiene juntos su definición y contexto.
        ),
        SplitNode(
            name="abbreviations",
            fields=["abbreviations"] # Cada abreviatura se conserva con su significado.
        ),
        SplitNode(
            name="references",
            fields=["references"] # Cada referencia bibliográfica se mantiene completa.
        ), 
        SplitNode(
            name="keywords",
            fields=["keywords"] # Términos que describen los temas de la guía.
        ),
        SplitNode(
            # Metadatos de uso auxiliares, fuera del contenido clínico.
            name="usage",
            fields=["_usage"]
        )
    ]
)