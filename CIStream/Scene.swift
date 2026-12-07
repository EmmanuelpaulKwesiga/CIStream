import SwiftUI

/// Listening scenes of the lab's 3D sound simulation.
/// Selecting a scene labels the session; in Wiener mode it also loads the Wiener preset.
enum SceneProfile: String, CaseIterable, Identifiable {
    case quiet      = "Quiet"
    case concert    = "Concert"
    case station    = "Station"
    case street     = "Street"
    case restaurant = "Restaurant"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .quiet:      return "moon.stars.fill"
        case .concert:    return "music.note"
        case .station:    return "tram.fill"
        case .street:     return "car.fill"
        case .restaurant: return "fork.knife"
        }
    }

    var color: Color {
        switch self {
        case .quiet:      return .blue
        case .concert:    return .purple
        case .station:    return .teal
        case .street:     return .red
        case .restaurant: return .orange
        }
    }

    // Wiener presets (used only in Wiener mode)
    var defaultSuppression: Float {
        switch self {
        case .quiet:      return 0.00
        case .concert:    return 0.30
        case .station:    return 0.50
        case .street:     return 0.45
        case .restaurant: return 0.40
        }
    }

    var defaultSCE: Float {
        switch self {
        case .quiet:      return 0.0
        case .concert:    return 0.2
        case .station:    return 0.2
        case .street:     return 0.1
        case .restaurant: return 0.3
        }
    }

    var defaultTreble: Float {
        switch self {
        case .quiet:      return 0.0
        case .concert:    return 0.15
        case .station:    return 0.2
        case .street:     return 0.15
        case .restaurant: return 0.25
        }
    }

    var description: String {
        switch self {
        case .quiet:      return "No background noise."
        case .concert:    return "Before a concert: instruments tuning and audience chatter."
        case .station:    return "Railway station: trains, announcements and crowd."
        case .street:     return "Street: traffic and passers-by."
        case .restaurant: return "Restaurant: background conversations and cutlery."
        }
    }
}
