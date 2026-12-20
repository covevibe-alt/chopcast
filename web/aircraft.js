// Approximate published figures: max take-off mass (t), wing area (m²), typical cruise TAS (km/h),
// service ceiling (ft). Good enough for comparing how different types ride; not for flight planning.
export const AIRCRAFT = [
  ['A220-300', 'Airbus A220-300', 70.9, 112.3, 829, 41000],
  ['A319', 'Airbus A319', 75.5, 122.6, 828, 39800],
  ['A320', 'Airbus A320', 78.0, 122.6, 828, 39800],
  ['A20N', 'Airbus A320neo', 79.0, 122.6, 833, 39800],
  ['A321', 'Airbus A321', 93.5, 122.6, 828, 39800],
  ['A21N', 'Airbus A321neo', 97.0, 122.6, 833, 39800],
  ['A333', 'Airbus A330-300', 242, 361.6, 871, 41100],
  ['A339', 'Airbus A330-900', 251, 465, 871, 41450],
  ['A359', 'Airbus A350-900', 283, 442, 903, 43100],
  ['A35K', 'Airbus A350-1000', 322, 464, 903, 41450],
  ['A388', 'Airbus A380', 575, 845, 903, 43000],
  ['B737', 'Boeing 737-700', 70.1, 124.6, 828, 41000],
  ['B738', 'Boeing 737-800', 79.0, 124.6, 842, 41000],
  ['B38M', 'Boeing 737 MAX 8', 82.2, 127, 839, 41000],
  ['B39M', 'Boeing 737 MAX 9', 88.3, 127, 839, 41000],
  ['B748', 'Boeing 747-8', 448, 554, 908, 43100],
  ['B752', 'Boeing 757-200', 115.7, 185.3, 854, 42000],
  ['B763', 'Boeing 767-300ER', 186.9, 283.3, 851, 43100],
  ['B772', 'Boeing 777-200ER', 297.6, 427.8, 905, 43100],
  ['B77W', 'Boeing 777-300ER', 351.5, 436.8, 905, 43100],
  ['B788', 'Boeing 787-8', 228, 360, 903, 43100],
  ['B789', 'Boeing 787-9', 254, 360, 903, 43100],
  ['B78X', 'Boeing 787-10', 254, 377, 903, 41100],
  ['E175', 'Embraer E175', 40.4, 72.7, 829, 41000],
  ['E190', 'Embraer E190', 51.8, 92.5, 829, 41000],
  ['E295', 'Embraer E195-E2', 61.5, 103, 833, 41000],
  ['CRJ9', 'Bombardier CRJ900', 38.3, 71.1, 850, 41000],
  ['DH8D', 'De Havilland Dash 8-400', 30.5, 63.1, 667, 27000],
  ['AT76', 'ATR 72-600', 23.0, 61.0, 510, 25000],
].map(([code, name, mtow, wing, tas, ceiling]) => ({ code, name, mtow, wing, tas, ceiling, wl: mtow / wing }));

// Reference ride: an A320 at cruise. Factor > 1 = you feel more than the reference aircraft would.
const REF = { wl: 78.0 / 122.6, tas: 828 };

/**
 * How strongly an aircraft responds to the same gust, relative to the A320.
 * From the classic gust load-factor relation  Δn ∝ ρ·V·a·U / (2·W/S):
 * response grows with airspeed V and shrinks with wing loading W/S.
 * Clamped so one weird spec can't produce silly numbers.
 */
export function rideFactor(ac) {
  const f = (ac.tas / REF.tas) / (ac.wl / REF.wl);
  return Math.min(1.5, Math.max(0.6, f));
}
