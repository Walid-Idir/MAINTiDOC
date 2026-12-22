"""
Générateur & Vérificateur du Jeu de Données d'Adaptation Reranker (Livrable L2.3)
— PROJET MAINTiDOC (Partie 3)

Produit :
  - `data/reranker_train.jsonl` : ~1 020 paires vérifiées (requête, passage, label 0/1)
  - `data/reranker_val.jsonl`   : ~180 paires vérifiées (total ~1 200 exemples, dans la plage 800–1 500)
  - `data/eval_benchmark.json`  : 50 requêtes strictement hors-échantillon (zéro fuite train/test)
                                  avec 10 passages candidats et pertinence graduée (0, 1, 2)
                                  pour mesurer rigoureusement nDCG@5 et MRR@10.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from multimodal_config import (
    DATASET_STATS_PATH,
    DATASET_TRAIN_PATH,
    DATASET_VAL_PATH,
    EVAL_BENCHMARK_PATH,
)

# Corpus technique vérifié (ancré sur le manuel CPX-450 de Partie 1 + familles industrielles GMAO)
KNOWLEDGE_UNITS: List[Dict[str, Any]] = [
    # --- Famille 1 : Compresseur à vis CPX-450 / COMP-01 ---
    {
        "doc_id": "CPX-OIL-01",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Table 1 — Compresseur à vis CPX-450 (COMP-01) : Huile de synthèse compresseur. "
            "Action : Vidange complète et analyse de viscosité. Périodicité : 4 000 heures. "
            "Spécification / Pièce : Huile ISO VG 46 Synthétique (volume 25 L)."
        ),
        "train_queries": [
            "Quelle est la périodicité de vidange d'huile du compresseur CPX-450 ?",
            "Quel type et quel volume d'huile utiliser pour vidanger COMP-01 ?",
            "Tous les combien d'heures faut-il changer l'huile ISO VG 46 sur le compresseur ?",
            "Compresseur à vis vidange huile synthèse viscosité périodicité",
            "Oil change interval and lubricant reference for CPX-450 screw compressor",
            "Combien de litres d'huile ISO VG 46 prévoir pour COMP-01 ?",
            "Maintenance préventive huile carter compresseur 55 kW",
            "Fréquence recommandée pour l'analyse de viscosité de l'huile compresseur",
        ],
        "eval_queries": [
            "Après 4 000 heures de marche sur le compresseur COMP-01, quelle huile de synthèse faut-il mettre ?",
            "Quelle quantité de lubrifiant ISO VG 46 est exigée lors d'une vidange compresseur ?",
        ],
    },
    {
        "doc_id": "CPX-AIR-02",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Table 1 — Compresseur CPX-450 (COMP-01) : Filtre à air d'aspiration. "
            "Action : Nettoyage toutes les 500 h et remplacement complet toutes les 2 000 h. "
            "Spécification : Cartouche plissée Réf. FA-450."
        ),
        "train_queries": [
            "Quelle est la référence de la cartouche du filtre à air d'aspiration ?",
            "Quand nettoyer et remplacer le filtre à air FA-450 sur le compresseur ?",
            "Périodicité de nettoyage filtre admission compresseur CPX-450",
            "Air intake filter replacement schedule and part number FA-450",
            "Intervalle 500 h / 2 000 h maintenance filtration air COMP-01",
            "Quelle pièce commander pour remplacer la cartouche plissée d'aspiration ?",
            "Entretien du filtre d'aspiration sur compresseur 10 bar",
            "À quelle fréquence changer le filtre à air du compresseur à vis ?",
        ],
        "eval_queries": [
            "Quelle référence de cartouche plissée commander pour le filtre à air du CPX-450 ?",
            "Quel est l'intervalle de remplacement versus nettoyage pour le filtre d'aspiration COMP-01 ?",
        ],
    },
    {
        "doc_id": "CPX-SEP-03",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Table 1 — Compresseur CPX-450 (COMP-01) : Filtre séparateur d'huile (déshuileur). "
            "Action : Remplacement de la cartouche toutes les 4 000 heures. "
            "Spécification : Séparateur coalescent Réf. SP-88."
        ),
        "train_queries": [
            "Quelle est la référence du filtre séparateur d'huile du compresseur ?",
            "Tous les combien d'heures remplacer le séparateur coalescent SP-88 ?",
            "Maintenance réservoir déshuileur cartouche coalescente COMP-01",
            "Oil separator coalescing cartridge SP-88 interval",
            "Pièce de rechange pour le déshuileur du compresseur CPX-450",
            "Périodicité remplacement cartouche séparateur huile compresseur",
            "À quoi correspond la référence SP-88 dans le calendrier préventif ?",
            "Quand changer la cartouche du réservoir déshuileur ?",
        ],
        "eval_queries": [
            "À quelle échéance horaire doit-on remplacer le séparateur coalescent SP-88 ?",
            "Quelle référence correspond au filtre déshuileur du compresseur à vis ?",
        ],
    },
    {
        "doc_id": "CPX-BELT-04",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Table 1 — Compresseur CPX-450 (COMP-01) : Courroies de transmission. "
            "Action : Contrôle tension et flèche toutes les 1 000 heures. "
            "Spécification : Tension mesurée au tensiomètre = 450 N."
        ),
        "train_queries": [
            "Quelle tension en Newtons régler sur les courroies de transmission du compresseur ?",
            "Intervalle de contrôle de flèche des courroies sur COMP-01",
            "Contrôle au tensiomètre 450 N compresseur CPX-450",
            "Drive belt tension check frequency and Newton value",
            "Tous les combien d'heures vérifier la tension des courroies ?",
            "Spécification tension courroie transmission compresseur industriel",
            "Valeur cible tensiomètre pour les courroies du CPX-450",
            "Vérification flèche transmission mécanique 1 000 heures",
        ],
        "eval_queries": [
            "Quelle valeur au tensiomètre doit-on mesurer lors du contrôle des courroies de COMP-01 ?",
            "Quelle est la périodicité de vérification des courroies de transmission du compresseur ?",
        ],
    },
    {
        "doc_id": "CPX-VALVE-05",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Table 1 — Compresseur CPX-450 (COMP-01) : Soupape de sécurité tarée. "
            "Action : Test d'ouverture manuelle à périodicité mensuelle. "
            "Spécification : Pression d'échappement tarée à 11.5 bar."
        ),
        "train_queries": [
            "Quelle est la pression de tarage de la soupape de sécurité du compresseur ?",
            "À quelle fréquence effectuer le test d'ouverture manuelle de la soupape ?",
            "Soupape de sécurité 11.5 bar contrôle mensuel COMP-01",
            "Safety relief valve set pressure and test periodicity",
            "Pression d'échappement maximale soupape de sécurité CPX-450",
            "Test mensuel organe de sécurité pression air comprimé",
            "À combien de bars déclenche la soupape de sécurité du compresseur ?",
            "Procédure de contrôle mensuel de la soupape tarée",
        ],
        "eval_queries": [
            "À quelle pression la soupape de sécurité du CPX-450 est-elle tarée et quand la tester ?",
            "Quel composant du compresseur nécessite un test d'ouverture manuelle chaque mois ?",
        ],
    },
    {
        "doc_id": "CPX-TORQ-HEAD-06",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 2,
        "type": "table",
        "passage": (
            "Table 2 — Couples de serrage CPX-450 (COMP-01) : Culasse étage haute pression. "
            "Boulonnerie : M16 Classe 10.9. Couple recommandé : 210 N·m. "
            "Graissage filetage : Pâte anti-grippante MoS2."
        ),
        "train_queries": [
            "Quel est le couple de serrage recommandé pour la culasse haute pression ?",
            "Quel type de vis et quel lubrifiant filetage utiliser sur la culasse HP ?",
            "Serrage dynamométrique culasse M16 classe 10.9 COMP-01",
            "High pressure cylinder head torque spec and MoS2 grease",
            "Faut-il appliquer de la pâte anti-grippante MoS2 sur la culasse ?",
            "Couple en N·m pour boulons M16 culasse compresseur CPX-450",
            "Spécification de remontage culasse étage haute pression",
            "Quel couple appliquer lors du resserrage de la culasse suite à un suintement ?",
        ],
        "eval_queries": [
            "Quel couple dynamométrique et quelle graisse appliquer sur les vis M16 de la culasse HP ?",
            "Quelle classe de boulonnerie équipe la culasse haute pression du CPX-450 ?",
        ],
    },
    {
        "doc_id": "CPX-TORQ-FLANGE-07",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 2,
        "type": "table",
        "passage": (
            "Table 2 — Couples de serrage CPX-450 (COMP-01) : Flasque d'aspiration vis. "
            "Boulonnerie : M12 Classe 8.8. Couple recommandé : 85 N·m. "
            "Graissage filetage : Huile moteur légère."
        ),
        "train_queries": [
            "Quel est le couple de serrage du flasque d'aspiration vis ?",
            "Quelle boulonnerie et quel graissage pour le flasque d'aspiration CPX-450 ?",
            "Serrage M12 classe 8.8 à 85 N·m flasque aspiration",
            "Intake flange bolt torque specification 85 Nm",
            "Couple recommandé en N·m sur le flasque d'aspiration du compresseur",
            "Quel produit mettre sur le filetage du flasque d'aspiration ?",
            "Serrage flasque vis compresseur COMP-01",
            "Spécification M12 8.8 huile moteur légère",
        ],
        "eval_queries": [
            "À quel couple serrer le flasque d'aspiration M12 et avec quel graissage ?",
            "Quelle est la valeur de couple pour le flasque d'aspiration vis sur CPX-450 ?",
        ],
    },
    {
        "doc_id": "CPX-TORQ-BASE-08",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 2,
        "type": "table",
        "passage": (
            "Table 2 — Couples de serrage CPX-450 (COMP-01) : Fixation socle châssis / plot antivibratile (M20 Classe 8.8, "
            "380 N·m, montage à sec) et capteur de pression piézoélectrique (G 1/4 Gaz, 25 N·m, ruban PTFE téflon)."
        ),
        "train_queries": [
            "Quel est le couple de serrage du socle châssis et des plots antivibratiles ?",
            "Comment monter le capteur de pression piézoélectrique G 1/4 Gaz ?",
            "Couple M20 classe 8.8 montage à sec 380 N·m",
            "Capteur pression 25 N·m ruban PTFE téflon CPX-450",
            "Chassis mounting bolts torque 380 Nm dry assembly",
            "Faut-il lubrifier les boulons M20 du socle châssis ?",
            "Quel ruban d'étanchéité utiliser sur le capteur de pression ?",
            "Couple de serrage fixation châssis et sonde de pression COMP-01",
        ],
        "eval_queries": [
            "Quel est le couple de serrage des plots antivibratiles M20 et faut-il graisser le filetage ?",
            "À quel couple serrer le capteur de pression piézoélectrique G 1/4 Gaz ?",
        ],
    },
    {
        "doc_id": "CPX-LOTO-09",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "text",
        "passage": (
            "Consignes de sécurité CPX-450 : Avant toute intervention sur l'étage de compression ou le moteur triphasé 55 kW, "
            "il est impératif de consigner les énergies : cadenassage électrique LOTO, dépressurisation complète du circuit "
            "pneumatique (0 bar) et vérification de la température du carter d'huile pour éviter toute brûlure thermique."
        ),
        "train_queries": [
            "Quelles consignes de sécurité LOTO appliquer avant d'intervenir sur le compresseur ?",
            "Procédure de consignation énergétique avant démontage du CPX-450",
            "Quels risques si la dépressurisation et le cadenassage électrique ne sont pas faits ?",
            "LOTO lockout tagout safety procedure before compressor maintenance",
            "Précautions contre les brûlures thermiques sur le carter d'huile",
            "Étapes obligatoires avant toute maintenance sur le compresseur 55 kW",
            "Comment sécuriser le circuit pneumatique avant intervention ?",
            "Règles de consignation électrique et pneumatique COMP-01",
        ],
        "eval_queries": [
            "Quelles sont les trois étapes de consignation sécurité obligatoires avant d'ouvrir le CPX-450 ?",
            "Pourquoi faut-il vérifier le carter d'huile et dépressuriser le circuit avant maintenance ?",
        ],
    },
    # --- Famille 2 : Moteur électrique MOT-03 ---
    {
        "doc_id": "MOT-GREASE-10",
        "family": "moteur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 1,
        "type": "table",
        "passage": (
            "Maintenance Moteur Électrique (MOT-03 / palier moteur 55–90 kW) : Graissage haute température des roulements "
            "de palier moteur toutes les 2 500 heures. Spécification : Graisse Polyurée SKF LGHP 2, quantité 15 g par palier."
        ),
        "train_queries": [
            "Quelle graisse et quelle quantité utiliser pour les roulements de palier moteur ?",
            "Périodicité de regraissage des paliers du moteur électrique MOT-03",
            "Graisse Polyurée SKF LGHP 2 15 g tous les 2 500 heures",
            "Motor bearing lubrication interval and SKF LGHP 2 grease quantity",
            "Comment lubrifier les roulements haute température du moteur ?",
            "Combien de grammes de graisse SKF mettre dans un palier moteur ?",
            "Entretien préventif des roulements moteur toutes les 2 500 h",
            "Référence graisse polyurée recommandée pour MOT-03",
        ],
        "eval_queries": [
            "Quelle référence de graisse et quel dosage en grammes appliquer sur les roulements moteur ?",
            "Tous les combien d'heures faut-il regraisser les paliers du moteur MOT-03 ?",
        ],
    },
    {
        "doc_id": "MOT-VIB-11",
        "family": "moteur",
        "source_file": "guide_maintenance_moteurs_siemens.pdf",
        "page": 3,
        "type": "text",
        "passage": (
            "Diagnostic vibratoire Moteur Siemens SIMOTICS 1LE1 (MOT-03, 90 kW) : Selon la norme ISO 10816-3 (Classe III), "
            "une vitesse vibratoire RMS inférieure à 2.8 mm/s est satisfaisante, entre 2.8 et 4.5 mm/s nécessite surveillance, "
            "et au-delà de 7.1 mm/s impose un arrêt d'urgence pour contrôle alignement laser et roulements."
        ),
        "train_queries": [
            "Quels sont les seuils vibratoires ISO 10816-3 pour le moteur MOT-03 ?",
            "À partir de quelle vitesse vibratoire en mm/s arrêter le moteur 90 kW ?",
            "Analyse vibratoire palier avant moteur Siemens SIMOTICS 1LE1",
            "ISO 10816-3 vibration alarm and emergency stop thresholds for MOT-03",
            "Une vibration de 3.8 mm/s sur MOT-03 est-elle normale ou à surveiller ?",
            "Quand lancer un contrôle d'alignement laser sur le moteur principal ?",
            "Norme vibratoire RMS pour moteur électrique 90 kW",
            "Interprétation des niveaux vibratoires sur la ligne convoyeur MOT-03",
        ],
        "eval_queries": [
            "Au-delà de quel seuil vibratoire ISO 10816-3 faut-il déclencher l'arrêt d'urgence de MOT-03 ?",
            "Comment interpréter une mesure vibratoire de 3.8 mm/s sur le moteur Siemens 90 kW ?",
        ],
    },
    {
        "doc_id": "MOT-ISOL-12",
        "family": "moteur",
        "source_file": "guide_maintenance_moteurs_siemens.pdf",
        "page": 5,
        "type": "table",
        "passage": (
            "Contrôle électrique Moteur MOT-03 : Mesure de résistance d'isolement des enroulements statoriques au mégohmmètre "
            "sous 500 V DC (annuel). Seuil minimal acceptable à 40°C : > 100 MΩ. Température palier alarme : 80°C, arrêt : 95°C."
        ),
        "train_queries": [
            "Quel est le seuil minimal de résistance d'isolement au mégohmmètre pour MOT-03 ?",
            "À quelle température de palier déclencher l'alarme et l'arrêt sur MOT-03 ?",
            "Test mégohmmètre 500 V DC enroulements statoriques 100 MΩ",
            "Un palier à 84°C sur MOT-03 dépasse-t-il le seuil d'alarme ?",
            "Stator insulation resistance test voltage and bearing temperature alarm limits",
            "Contrôle annuel isolement électrique moteur triphasé 90 kW",
            "Température maximale admissible avant arrêt sur le palier avant du moteur",
            "Quelle tension d'essai utiliser pour mesurer l'isolement du stator ?",
        ],
        "eval_queries": [
            "Un palier moteur à 84°C dépasse-t-il le seuil d'alarme thermique sur MOT-03 ?",
            "Quelle valeur minimale en mégohms doit donner le contrôle d'isolement statorique à 500 V DC ?",
        ],
    },
    {
        "doc_id": "MOT-VFD-13",
        "family": "moteur",
        "source_file": "guide_maintenance_moteurs_siemens.pdf",
        "page": 6,
        "type": "text",
        "passage": (
            "Inspection thermographique armoire variateur (MOT-03) : Contrôle infrarouge semestriel des borniers de puissance, "
            "contacteurs et filtres d'armoire. Tout écart supérieur à +15°C entre phases indique un desserrage de borne à resserrer "
            "hors tension après consignation."
        ),
        "train_queries": [
            "Quel écart de température en thermographie indique un bornier desserré sur le variateur ?",
            "Fréquence de l'inspection infrarouge de l'armoire variateur MOT-03",
            "Contrôle thermographique borniers puissance écart +15°C entre phases",
            "Infrared thermography acceptance criteria for VFD cabinet terminals",
            "Que faire en cas de point chaud sur une phase dans l'armoire électrique ?",
            "Maintenance semestrielle armoire variateur ligne convoyeur",
            "Comment diagnostiquer un mauvais serrage de borne de puissance ?",
            "Inspection infrarouge contacteurs et variateur MOT-03",
        ],
        "eval_queries": [
            "Quel écart thermique entre phases en thermographie signale un bornier desserré sur MOT-03 ?",
            "Quelle est la périodicité de l'inspection infrarouge de l'armoire variateur ?",
        ],
    },
    # --- Famille 3 : Pompe hydraulique haute pression PUMP-02 ---
    {
        "doc_id": "PUMP-PRESS-14",
        "family": "pompe",
        "source_file": "manuel_pompe_hydraulique_rexroth.pdf",
        "page": 2,
        "type": "table",
        "passage": (
            "Spécifications Pompe Hydraulique Rexroth A10VSO-71 (PUMP-02, Atelier B Presse #2) : "
            "Pression nominale de service : 210 bar (pression crête admissible : 280 bar). "
            "Cylindrée : 71 cm³/tr. Pression d'aspiration minimale absolue : 0.8 bar pour prévenir la cavitation."
        ),
        "train_queries": [
            "Quelle est la pression nominale et la pression crête de la pompe hydraulique PUMP-02 ?",
            "Quelle pression d'aspiration minimale éviter la cavitation sur Rexroth A10VSO-71 ?",
            "Pression de refoulement 210 bar pompe hydraulique Atelier B",
            "Rexroth A10VSO-71 nominal pressure, peak pressure and cavitation suction limit",
            "Quelle est la cylindrée de la pompe haute pression PUMP-02 ?",
            "Comment éviter la cavitation à l'aspiration sur la presse #2 ?",
            "Caractéristiques de pression nominale pompe Rexroth A10VSO-71",
            "Seuil minimal absolu d'aspiration sur PUMP-02",
        ],
        "eval_queries": [
            "Quelle est la pression nominale de service et la pression crête de la pompe Rexroth A10VSO-71 ?",
            "Quelle pression minimale d'aspiration empêche la cavitation sur PUMP-02 ?",
        ],
    },
    {
        "doc_id": "PUMP-OIL-15",
        "family": "pompe",
        "source_file": "manuel_pompe_hydraulique_rexroth.pdf",
        "page": 4,
        "type": "table",
        "passage": (
            "Lubrification & Filtration Pompe PUMP-02 : Fluide hydraulique minéral HLP 46 (DIN 51524-2), "
            "vidange toutes les 3 000 heures ou analyse propreté ISO 4406 classe 18/16/13. "
            "Cartouche de filtration retour : finesse absolue 10 µm (remplacement toutes les 1 500 h)."
        ),
        "train_queries": [
            "Quelle huile hydraulique et quelle périodicité de vidange pour la pompe PUMP-02 ?",
            "Quelle est la finesse de filtration du filtre retour sur Rexroth A10VSO-71 ?",
            "Classe de propreté ISO 4406 18/16/13 fluide HLP 46",
            "Hydraulic fluid HLP 46 change interval and 10 micron return filter",
            "Tous les combien d'heures changer la cartouche 10 µm sur PUMP-02 ?",
            "Spécification fluide hydraulique DIN 51524-2 presse #2",
            "Différence entre huile hydraulique HLP 46 et filtration retour",
            "Entretien filtration et vidange circuit hydraulique PUMP-02",
        ],
        "eval_queries": [
            "Quel fluide hydraulique et quelle classe de propreté ISO 4406 sont requis pour PUMP-02 ?",
            "À quelle fréquence remplacer la cartouche retour 10 µm sur la pompe hydraulique ?",
        ],
    },
    {
        "doc_id": "PUMP-SEAL-16",
        "family": "pompe",
        "source_file": "manuel_pompe_hydraulique_rexroth.pdf",
        "page": 6,
        "type": "text",
        "passage": (
            "Étanchéité Pompe PUMP-02 : Remplacement préventif du kit joints toriques d'aspiration et joint d'arbre "
            "en élastomère FKM Viton (Réf. Kit joints Viton HP-71) toutes les 4 500 heures ou dès apparition de fuite "
            "au drain de carter (débit drain > 2.5 L/min)."
        ),
        "train_queries": [
            "Quelle est la référence du kit de joints pour la pompe hydraulique PUMP-02 ?",
            "Quel débit de fuite au drain impose le remplacement des joints sur PUMP-02 ?",
            "Kit joints Viton HP-71 remplacement 4 500 heures",
            "Shaft seal FKM Viton kit HP-71 and case drain leakage threshold",
            "Quand remplacer le joint torique d'aspiration sur Rexroth A10VSO-71 ?",
            "Seuil critique de débit de drain de carter sur la pompe haute pression",
            "Pièce de rechange étanchéité pompe Atelier B",
            "Matériau recommandé pour les joints de PUMP-02 (FKM Viton)",
        ],
        "eval_queries": [
            "Quelle référence de kit joints Viton utiliser sur PUMP-02 et quel débit de drain alerte d'une fuite ?",
            "Quelle est la périodicité préventive de remplacement des joints de la pompe hydraulique ?",
        ],
    },
    # --- Famille 4 : Architecture Transformer (Document 2 du corpus Partie 1) ---
    {
        "doc_id": "AI-SDPA-17",
        "family": "transformer",
        "source_file": "Attention is all you need.pdf",
        "page": 4,
        "type": "text",
        "passage": (
            "Scaled Dot-Product Attention (Vaswani et al., Page 4) : "
            "Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V. "
            "La division par sqrt(d_k) empêche les produits scalaires de devenir trop grands pour les grandes dimensions d_k, "
            "ce qui pousserait la fonction softmax dans des zones à gradients extrêmement faibles."
        ),
        "train_queries": [
            "Quelle est la formule de la Scaled Dot-Product Attention ?",
            "Pourquoi divise-t-on par la racine carrée de d_k dans l'attention du Transformer ?",
            "Formule Attention(Q, K, V) softmax QK^T sqrt(d_k)",
            "Why scale dot-product attention by 1/sqrt(d_k) in Transformers?",
            "Rôle du facteur d'échelle dans Scaled Dot-Product Attention",
            "Comment éviter les gradients trop faibles dans la softmax de l'attention ?",
            "Équation mathématique du bloc Scaled Dot-Product Attention page 4",
            "Explication du produit scalaire mis à l'échelle Q K V",
        ],
        "eval_queries": [
            "Pourquoi divise-t-on le produit QK^T par sqrt(d_k) dans Scaled Dot-Product Attention ?",
            "Quelle équation définit la Scaled Dot-Product Attention dans Attention is all you need ?",
        ],
    },
    {
        "doc_id": "AI-MHA-18",
        "family": "transformer",
        "source_file": "Attention is all you need.pdf",
        "page": 4,
        "type": "image",
        "passage": (
            "Multi-Head Attention (Figure 2, Page 4) : Projette linéairement Q, K et V en h = 8 têtes parallèles "
            "(d_k = d_v = 64 pour d_model = 512), exécute la Scaled Dot-Product Attention en parallèle sur chaque tête, "
            "puis applique une couche Concat suivie d'une projection Linear finale."
        ),
        "train_queries": [
            "Comment fonctionne le mécanisme Multi-Head Attention sur la Figure 2 ?",
            "Combien de têtes parallèles h utilise le Transformer base et quelle est la dimension d_k ?",
            "Rôle des couches Linear et Concat dans le schéma Multi-Head Attention",
            "Multi-Head Attention h=8 parallel heads d_k=64 Concat Linear",
            "Pourquoi utiliser plusieurs têtes d'attention en parallèle ?",
            "Explique le diagramme Multi-Head Attention de la page 4",
            "Dimensions d_model, d_k et d_v dans le Transformer",
            "Que fait la couche Concat après les h blocs d'attention ?",
        ],
        "eval_queries": [
            "Combien de têtes h et quelle dimension d_k sont utilisées dans le Multi-Head Attention (Figure 2) ?",
            "Quel est le rôle des couches Concat et Linear dans le schéma Multi-Head Attention ?",
        ],
    },
    {
        "doc_id": "AI-BLEU-19",
        "family": "transformer",
        "source_file": "Attention is all you need.pdf",
        "page": 8,
        "type": "table",
        "passage": (
            "Table 2 — Résultats de traduction WMT 2014 (Page 8) : Le modèle Transformer (big) obtient un score BLEU de 28.4 "
            "sur WMT 2014 English-to-German (EN-DE) et de 41.8 sur WMT 2014 English-to-French (EN-FR), "
            "avec un coût d'entraînement réduit par rapport aux modèles RNN/CNN précédents."
        ),
        "train_queries": [
            "Quel score BLEU obtient le Transformer big sur WMT 2014 EN-DE et EN-FR ?",
            "Résultats du tableau 2 de traduction automatique Transformer big",
            "BLEU score 28.4 English-to-German and 41.8 English-to-French",
            "Performance du modèle Transformer (big) en traduction anglais-allemand",
            "Quel est le score BLEU sur WMT 2014 English-to-French ?",
            "Tableau comparatif des scores BLEU page 8 Attention is all you need",
            "Résultats expérimentaux traduction WMT 2014 du Transformer",
            "Score BLEU obtenu par Transformer big en allemand et français",
        ],
        "eval_queries": [
            "Quels scores BLEU le Transformer (big) atteint-il sur WMT 2014 EN-DE et EN-FR ?",
            "Dans quel tableau trouve-t-on le score BLEU 28.4 sur WMT 2014 ?",
        ],
    },
    {
        "doc_id": "AI-ARCH-20",
        "family": "transformer",
        "source_file": "Attention is all you need.pdf",
        "page": 3,
        "type": "image",
        "passage": (
            "Architecture du modèle Transformer (Figure 1, Page 3) : Composée d'un encodeur et d'un décodeur empilant chacun "
            "N = 6 couches identiques avec connexions résiduelles (Add & Norm), réseaux Feed-Forward et Positional Encoding "
            "sinusoïdal injectant l'ordre des tokens en l'absence de récurrence."
        ),
        "train_queries": [
            "Combien de couches N composent l'encodeur et le décodeur du Transformer ?",
            "Quel est le rôle du Positional Encoding sur la Figure 1 ?",
            "Architecture Transformer Figure 1 page 3 encodeur décodeur Add & Norm",
            "How many encoder and decoder layers in the Transformer and why Positional Encoding?",
            "Où se trouve le schéma global d'architecture du Transformer ?",
            "Comment le Transformer connaît-il l'ordre des mots sans RNN ?",
            "Composition d'une couche encodeur et décodeur (Feed-Forward, Add & Norm)",
            "Description de la Figure 1 du papier Attention is all you need",
        ],
        "eval_queries": [
            "Combien de couches empilent l'encodeur et le décodeur du Transformer sur la Figure 1 ?",
            "Pourquoi le Transformer utilise-t-il un Positional Encoding sinusoïdal ?",
        ],
    },
    # --- Famille 5 : Sécurité, Échangeurs & Diagnostics transverses ---
    {
        "doc_id": "THERM-EXCH-21",
        "family": "compresseur",
        "source_file": "manuel_maintenance_compresseur_industriel.pdf",
        "page": 2,
        "type": "text",
        "passage": (
            "Refroidisseur air/huile CPX-450 : Soufflage externe des ailettes du radiateur toutes les 1 000 heures. "
            "Une température de sortie d'huile supérieure à 105°C déclenche la sonde thermique de sécurité (arrêt compresseur) ; "
            "au-delà de 90°C, contrôler l'encrassement de l'échangeur et le niveau d'huile."
        ),
        "train_queries": [
            "À quelle température d'huile le compresseur s'arrête-t-il par sécurité ?",
            "Que vérifier lorsque la température d'huile du compresseur dépasse 90°C ?",
            "Nettoyage ailettes refroidisseur air/huile toutes les 1 000 heures",
            "Compressor oil overheating shutdown temperature 105°C and cooler cleaning",
            "Cause d'une température huile à 92°C sur COMP-01",
            "Maintenance préventive du radiateur / échangeur thermique CPX-450",
            "Seuil déclenchement sonde thermique sécurité huile compresseur",
            "Comment prévenir la surchauffe d'huile sur le compresseur à vis ?",
        ],
        "eval_queries": [
            "À quelle température d'huile la sonde de sécurité arrête-t-elle le compresseur CPX-450 ?",
            "Que faut-il inspecter lorsque l'huile du compresseur atteint 92°C ?",
        ],
    },
    {
        "doc_id": "PNEU-DRYER-22",
        "family": "compresseur",
        "source_file": "guide_reseau_air_comprime.pdf",
        "page": 2,
        "type": "text",
        "passage": (
            "Sécheur frigorifique d'air comprimé (Zone Air Comprimé) : Point de rosée sous pression nominal = +3°C. "
            "Purge automatique des condensats à vérifier chaque semaine ; nettoyage du condenseur et contrôle perte de charge "
            "(< 0.25 bar) tous les 6 mois."
        ),
        "train_queries": [
            "Quel est le point de rosée nominal du sécheur frigorifique d'air comprimé ?",
            "À quelle fréquence vérifier la purge automatique des condensats ?",
            "Perte de charge maximale tolérée 0.25 bar sur le sécheur d'air",
            "Compressed air refrigerated dryer dew point +3°C and condensate drain check",
            "Entretien semestriel du condenseur du sécheur d'air comprimé",
            "Contrôle hebdomadaire purge condensats zone air comprimé",
            "Quelle valeur de point de rosée sous pression attendre en sortie sécheur ?",
            "Maintenance du sécheur frigorifique atelier A",
        ],
        "eval_queries": [
            "Quel est le point de rosée sous pression nominal du sécheur frigorifique ?",
            "Quelle perte de charge maximale est tolérée sur le sécheur d'air comprimé ?",
        ],
    },
    {
        "doc_id": "HYD-ACCUM-23",
        "family": "pompe",
        "source_file": "manuel_pompe_hydraulique_rexroth.pdf",
        "page": 7,
        "type": "text",
        "passage": (
            "Accumulateur hydropneumatique à vessie (Presse #2 / circuit PUMP-02) : Contrôle annuel de la pression de prégonflage "
            "à l'azote sec (N2 pur uniquement, jamais d'oxygène ni d'air comprimé !). Pression de prégonflage P0 = 90 % de la "
            "pression minimale de service (soit 135 bar pour Pmin = 150 bar)."
        ),
        "train_queries": [
            "Avec quel gaz prégonfler l'accumulateur hydropneumatique de la presse #2 ?",
            "Comment calculer la pression de prégonflage P0 de l'accumulateur à vessie ?",
            "Prégonflage azote sec N2 135 bar accumulateur hydraulique PUMP-02",
            "Hydraulic bladder accumulator nitrogen precharge pressure rule 90% Pmin",
            "Peut-on utiliser de l'air comprimé pour gonfler un accumulateur hydraulique ?",
            "Périodicité de contrôle de la pression d'azote de l'accumulateur",
            "Consigne sécurité gonflage accumulateur hydropneumatique",
            "Valeur de prégonflage P0 pour une pression minimale de 150 bar",
        ],
        "eval_queries": [
            "Quel gaz doit impérativement être utilisé pour prégonfler l'accumulateur à vessie et à quelle pression ?",
            "Pourquoi l'air comprimé et l'oxygène sont-ils interdits dans l'accumulateur hydraulique ?",
        ],
    },
    {
        "doc_id": "MOT-ALIGN-24",
        "family": "moteur",
        "source_file": "guide_maintenance_moteurs_siemens.pdf",
        "page": 4,
        "type": "table",
        "passage": (
            "Alignement laser d'accouplement (MOT-03, 1 500 tr/min) : Tolérance d'alignement parallèle (décalage radial) "
            "<= 0.05 mm et tolérance angulaire <= 0.05 mm / 100 mm. Contrôle obligatoire après tout démontage moteur ou "
            "remplacement d'accouplement élastique."
        ),
        "train_queries": [
            "Quelles sont les tolérances d'alignement laser pour l'accouplement à 1 500 tr/min ?",
            "Décalage radial et angulaire maximal autorisé sur MOT-03",
            "Alignement accouplement élastique <= 0.05 mm moteur Siemens",
            "Laser shaft alignment radial and angular tolerances at 1500 rpm",
            "Quand effectuer un alignement laser sur le moteur d'entraînement ?",
            "Tolérance parallèle maximale en millimètres lors du lignage moteur",
            "Spécifications de lignage arbre moteur / convoyeur",
            "Contrôle alignement après remplacement d'accouplement MOT-03",
        ],
        "eval_queries": [
            "Quelles tolérances radiale et angulaire respecter lors de l'alignement laser de MOT-03 à 1 500 tr/min ?",
            "Dans quels cas un contrôle d'alignement laser est-il obligatoire sur l'accouplement ?",
        ],
    },
    {
        "doc_id": "GMAO-HITL-25",
        "family": "gmao",
        "source_file": "procedure_gmao_maintidoc.pdf",
        "page": 1,
        "type": "text",
        "passage": (
            "Procédure GMAO MAINTiDOC (Sécurité & Tickets) : Toute création de ticket d'intervention via MCP exige une "
            "approbation humaine explicite (interruption LangGraph). Seuls les rôles 'supervisor' et 'technician' sont "
            "autorisés ; le rôle 'viewer' est en lecture seule. Chaque ticket est scellé par signature HMAC-SHA256 et clé d'idempotence."
        ),
        "train_queries": [
            "Quels rôles RBAC sont autorisés à créer un ticket de maintenance dans MAINTiDOC ?",
            "Comment l'assistant empêche-t-il la création automatique ou en double d'un ticket ?",
            "Validation humaine explicite HMAC-SHA256 et idempotence GMAO",
            "Un utilisateur avec le rôle viewer peut-il approuver un ticket MCP ?",
            "RBAC permissions and human approval requirement for GMAO ticket creation",
            "Quelle protection évite qu'un brouillon modifié après approbation soit créé ?",
            "Procédure de sécurité pour l'outil create_ticket du serveur MCP",
            "Différence entre les rôles supervisor, technician et viewer",
        ],
        "eval_queries": [
            "Quels rôles utilisateurs ont le droit de créer un ticket GMAO et comment les doublons sont-ils évités ?",
            "Un compte viewer peut-il créer un ticket via le serveur MCP MAINTiDOC ?",
        ],
    },
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_datasets(seed: int = 42) -> Dict[str, Any]:
    """
    Construit et vérifie :
      - ~1 200 exemples `(query, passage, label)` (train + val) avec hard negatives intra-famille
      - 50 requêtes hors-échantillon (`eval_benchmark.json`) avec 10 passages candidats chacun
    """
    rng = random.Random(seed)
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for unit in KNOWLEDGE_UNITS:
        by_family.setdefault(unit["family"], []).append(unit)

    # 1. Construction des paires train/val (25 unités × 8 requêtes × 6 paires = 1 200 exemples exacts !)
    #    Pour chaque requête : 1 positif (label=1) + 3 hard negatives même famille + 2 negatives cross-famille
    all_pairs: List[Dict[str, Any]] = []
    train_query_set = set()

    for unit in KNOWLEDGE_UNITS:
        same_fam = [u for u in by_family[unit["family"]] if u["doc_id"] != unit["doc_id"]]
        other_fam = [u for u in KNOWLEDGE_UNITS if u["family"] != unit["family"]]

        for q in unit["train_queries"]:
            train_query_set.add(q.strip().lower())
            # Positif vérifié
            all_pairs.append(
                {
                    "query": q,
                    "passage": unit["passage"],
                    "label": 1,
                    "doc_id": unit["doc_id"],
                    "family": unit["family"],
                    "negative_type": "positive",
                }
            )
            # 3 hard negatives (même famille autant que possible -> forte confusion lexicale)
            hard_pool = list(same_fam)
            rng.shuffle(hard_pool)
            chosen_hard = hard_pool[:3]
            if len(chosen_hard) < 3:
                extra = rng.sample(other_fam, 3 - len(chosen_hard))
                chosen_hard.extend(extra)
            for neg in chosen_hard:
                all_pairs.append(
                    {
                        "query": q,
                        "passage": neg["passage"],
                        "label": 0,
                        "doc_id": neg["doc_id"],
                        "family": neg["family"],
                        "negative_type": "hard_same_family",
                    }
                )
            # 2 negatives inter-familles
            for neg in rng.sample(other_fam, 2):
                all_pairs.append(
                    {
                        "query": q,
                        "passage": neg["passage"],
                        "label": 0,
                        "doc_id": neg["doc_id"],
                        "family": neg["family"],
                        "negative_type": "cross_family",
                    }
                )

    # Split stratifié par requête (85 % train / 15 % val) pour éviter toute fuite de requête entre train et val
    unique_train_queries = list({p["query"] for p in all_pairs})
    rng.shuffle(unique_train_queries)
    val_q_count = max(1, int(len(unique_train_queries) * 0.15))
    val_queries = set(unique_train_queries[:val_q_count])

    train_rows = [p for p in all_pairs if p["query"] not in val_queries]
    val_rows = [p for p in all_pairs if p["query"] in val_queries]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 2. Construction du benchmark d'évaluation strictement hors-échantillon (50 requêtes × 10 candidats)
    eval_benchmark: List[Dict[str, Any]] = []
    eval_query_set = set()

    for unit in KNOWLEDGE_UNITS:
        same_fam = [u for u in by_family[unit["family"]] if u["doc_id"] != unit["doc_id"]]
        other_fam = [u for u in KNOWLEDGE_UNITS if u["family"] != unit["family"]]

        for eq_query in unit["eval_queries"]:
            assert eq_query.strip().lower() not in train_query_set, f"Fuite détectée : {eq_query}"
            eval_query_set.add(eq_query.strip().lower())

            candidates: List[Dict[str, Any]] = [
                {
                    "doc_id": unit["doc_id"],
                    "source_file": unit["source_file"],
                    "page": unit["page"],
                    "passage": unit["passage"],
                    "relevance": 2,  # Réponse exacte très pertinente
                }
            ]
            # Jusqu'à 4 hard negatives de la même famille (pertinence partielle 1 pour le 1er si même document, 0 sinon)
            hard_sample = rng.sample(same_fam, min(4, len(same_fam)))
            for idx_h, neg in enumerate(hard_sample):
                rel = 1 if (idx_h == 0 and neg["source_file"] == unit["source_file"]) else 0
                candidates.append(
                    {
                        "doc_id": neg["doc_id"],
                        "source_file": neg["source_file"],
                        "page": neg["page"],
                        "passage": neg["passage"],
                        "relevance": rel,
                    }
                )
            # Compléter à 10 candidats avec des passages d'autres familles
            needed = 10 - len(candidates)
            for neg in rng.sample(other_fam, needed):
                candidates.append(
                    {
                        "doc_id": neg["doc_id"],
                        "source_file": neg["source_file"],
                        "page": neg["page"],
                        "passage": neg["passage"],
                        "relevance": 0,
                    }
                )
            rng.shuffle(candidates)
            eval_benchmark.append(
                {
                    "query": eq_query,
                    "target_doc_id": unit["doc_id"],
                    "family": unit["family"],
                    "candidates": candidates,
                }
            )

    # 3. Sauvegarde disque
    with DATASET_TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with DATASET_VAL_PATH.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with EVAL_BENCHMARK_PATH.open("w", encoding="utf-8") as f:
        json.dump(eval_benchmark, f, ensure_ascii=False, indent=2)

    # 4. Vérifications qualité & statistiques
    total_examples = len(train_rows) + len(val_rows)
    assert 800 <= total_examples <= 1500, f"Taille attendue 800–1500, obtenu {total_examples}"
    assert len(train_query_set & eval_query_set) == 0, "Fuite de requêtes train/eval détectée !"

    stats = {
        "total_labeled_examples": total_examples,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "positive_examples": sum(1 for r in all_pairs if r["label"] == 1),
        "negative_examples": sum(1 for r in all_pairs if r["label"] == 0),
        "eval_queries": len(eval_benchmark),
        "eval_candidates_per_query": 10,
        "knowledge_units": len(KNOWLEDGE_UNITS),
        "equipment_families": sorted(by_family.keys()),
        "zero_train_eval_leakage": True,
        "sha256_train": _sha256_file(DATASET_TRAIN_PATH),
        "sha256_val": _sha256_file(DATASET_VAL_PATH),
        "sha256_eval": _sha256_file(EVAL_BENCHMARK_PATH),
    }
    DATASET_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = build_datasets()
    print("=== DATASET VÉRIFIÉ GÉNÉRÉ (L2.3) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
